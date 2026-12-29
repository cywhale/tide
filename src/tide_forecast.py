from __future__ import annotations

import re
import threading
import time
from datetime import date as date_cls, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import requests
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel

import src.config as config
from src.model_utils import get_tide_series, get_tide_time
from src.store_adapter import COORDINATE_ERROR, valid_lonlat

REFERENCE_TEXT = "TPXO9_atlas_v5 relative to MSL (NTDE 1983–2001)"
# v0.3.0 Stage 3: the reference reflects the ACTIVE store schema (rollback
# can serve either), derived from the adapter at response time.
_REFERENCE_BY_SCHEMA = {
    "tpxo10-cgrid-v1": "TPXO10_atlas_v2 relative to MSL (NTDE 1983–2001)",
    "legacy-tpxo9": REFERENCE_TEXT,
}


def _reference_text() -> str:
    adapter = getattr(config, "adapter", None)
    if adapter is not None:
        return _REFERENCE_BY_SCHEMA.get(adapter.schema, REFERENCE_TEXT)
    return REFERENCE_TEXT
USNO_ENDPOINT = "https://aa.usno.navy.mil/api/rstt/oneday"
USNO_CACHE_TTL_SECONDS = 6 * 3600  # 6 hours
TZ_PATTERN = re.compile(r"([+-]?)(\d{1,2}):([0-5]\d)", re.ASCII)
# At most two digits before the point: +0800 and +0010 are not hours.
TZ_HOURS_PATTERN = re.compile(r"[+-]?(?:\d{1,2}(?:\.\d*)?|\.\d+)", re.ASCII)
TZ_HOURS = (-12, 14)
CLOCK_PATTERN = re.compile(r"([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?", re.ASCII)

# For a reply that depends on the current time or lacks sun/moon data. nginx
# obeys and removes the second header; the first also reaches other caches.
# A handler that returns its own Response must pass these to that Response.
NO_STORE = {"Cache-Control": "no-store", "X-Accel-Expires": "0"}

forecast_router = APIRouter(tags=["Tide"])
_usno_lock = threading.Lock()


class TideExtreme(BaseModel):
    phen: str
    time: str
    height: float


class AstroEvent(BaseModel):
    phen: str
    time: str


class MoonPhase(BaseModel):
    closestphase: Optional[Dict[str, str]] = None
    curphase: Optional[str] = None
    fracillum: Optional[str] = None


class Astro(NamedTuple):
    """What a USNO reply says about one day; None where it says nothing."""
    sun: Optional[List[AstroEvent]] = None
    moon: Optional[List[AstroEvent]] = None
    phase: Optional[MoonPhase] = None


_usno_cache: Dict[str, Tuple[float, Astro]] = {}    # complete replies only


class DayForecast(BaseModel):
    local_date: str
    moonphase: Optional[MoonPhase] = None
    moon: Optional[List[AstroEvent]] = None
    sun: Optional[List[AstroEvent]] = None
    tide: List[TideExtreme]


class TideForecastResponse(BaseModel):
    meta: Dict[str, Any]
    days: List[DayForecast]


@forecast_router.get(
    "/api/tide/forecast",
    response_model=TideForecastResponse,
    summary="Daily tide extremes (high tide/low tide) plus sun/moon phases/events",
    responses={400: {   # documentation only
        "description": "Invalid coordinates, `date`, or `tz`, or a point outside the tide grid coverage.",
        "content": {"application/json": {"example": {"detail": COORDINATE_ERROR}}},
    }},
)
def tide_forecast(
    response: Response,
    lon: float = Query(
        ...,
        description="Longitude in degrees, in [-180, 180] or [0, 360].",
        json_schema_extra={"example": 123.442},
    ),
    lat: float = Query(
        ...,
        description="Latitude in degrees [-90, 90]",
        json_schema_extra={"example": 25.086},
    ),
    date: Optional[str] = Query(
        None,
        description="Local date in YYYY-MM-DD; defaults to today in tz",
        json_schema_extra={"example": "2025-01-11"},
    ),
    tz: Union[str, float, int] = Query(
        "+00:00",
        description="Timezone offset from -12:00 to +14:00, as ±HH:MM or numeric hours, e.g. +08:00, -05:30, 8, 5.5. Defaults to UTC.",
        json_schema_extra={"example": "+08:00"},
    ),
):
    """
    Return tide HIGH/LOW events plus sun/moon rise/set and phases for a single local day.

    Sun/moon data courtesy of the U.S. Navy Astronomical Applications Dept. (USNO API: https://aa.usno.navy.mil/data/api).

    #### Usage
    * e.g. `/api/tide/forecast?lon=123.442&lat=25.086&date=2025-01-11&tz=%2B08:00`
    * Equivalent longitudes, such as 270 and -90, give the same forecast; `meta.lon` is the longitude as given.
    * A `tz` outside -12:00 to +14:00, with 60 or more minutes, or without its colon (`0800`) returns HTTP 400. In a URL, write its `+` as `%2B`.
    * `meta.status` is empty, or says why sun/moon data is missing or incomplete. The tide events do not depend on it.
    """
    _validate_coordinates(lon, lat)
    tzinfo, tz_label, tz_request = _parse_timezone(tz)
    local_day = _resolve_local_day(date, tzinfo)
    local_start = datetime(
        local_day.year, local_day.month, local_day.day, tzinfo=tzinfo
    )
    try:
        # pad one hour on both ends so extrema at the boundaries still get neighbors
        calc_start = (local_start - timedelta(hours=1)).astimezone(timezone.utc)
        calc_end = (local_start + timedelta(hours=24, minutes=59, seconds=59)).astimezone(timezone.utc)
    except OverflowError as exc:    # the first or last day that datetime can hold
        raise _invalid_date() from exc
    tide_time, tide_datetimes = get_tide_time(calc_start, calc_end)

    z_amp, z_ph = _select_point_constants(lon, lat)
    tide_series = get_tide_series(
        z_amp,
        z_ph,
        config.cons,
        tide_time,
        format="netcdf",
        unit="cm",
        drop_mask=True,
    )
    tide_events = _build_tide_events(tide_datetimes, tide_series, local_day, tzinfo)

    astro, usno_status = _fetch_usno_oneday(
        local_day, lat, _signed_longitude(lon), tz_request, tzinfo
    )
    astro = astro or Astro()
    if not date or usno_status:
        response.headers.update(NO_STORE)

    return {
        "meta": {
            "lon": float(lon),
            "lat": float(lat),
            "timezone": tz_label,
            "reference": _reference_text(),
            "status": usno_status,
        },
        "days": [
            {
                "local_date": local_start.isoformat(),
                "moonphase": astro.phase,
                "moon": astro.moon,
                "sun": astro.sun,
                "tide": tide_events,
            }
        ],
    }


def _validate_coordinates(lon: float, lat: float) -> None:
    if not valid_lonlat(lon, lat):
        raise HTTPException(status_code=400, detail=COORDINATE_ERROR)


def _signed_longitude(lon: float) -> float:
    """The same meridian in [-180, 180], the range USNO takes; rounding to
    1e-9 degree makes 359.99 the same request as -0.01."""
    return round(lon - 360.0, 9) if lon > 180.0 else lon


def _parse_timezone(
    tz_value: Union[str, float, int]
) -> Tuple[timezone, str, str]:
    tz_text = str(tz_value).strip()
    match = TZ_PATTERN.fullmatch(tz_text)
    if tz_text.upper() in ("", "Z"):
        hours_exact = Decimal(0)
    elif match:
        hours_exact = Decimal(match.group(2)) + Decimal(match.group(3)) / 60
        if match.group(1) == "-":
            hours_exact = -hours_exact
    elif TZ_HOURS_PATTERN.fullmatch(tz_text):
        hours_exact = Decimal(tz_text)
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid tz format. Use ±HH:MM or numeric hours.",
        )
    # As written: a float or a rounded value could fall inside the limits.
    if not TZ_HOURS[0] <= hours_exact <= TZ_HOURS[1]:
        raise HTTPException(
            status_code=400,
            detail="Invalid tz. It must be between -12:00 and +14:00.",
        )

    minutes_total = round(float(hours_exact) * 60)
    tzinfo = timezone(timedelta(minutes=minutes_total))
    sign = "+" if minutes_total >= 0 else "-"
    abs_minutes = abs(minutes_total)
    hours = abs_minutes // 60
    minutes = abs_minutes % 60
    label = f"{sign}{hours:02d}:{minutes:02d}"
    hours_float = minutes_total / 60.0
    request_value = (
        str(int(hours_float))
        if minutes_total % 60 == 0
        else f"{hours_float:.4f}".rstrip("0").rstrip(".")
    )
    return tzinfo, label, request_value


def _invalid_date() -> HTTPException:
    return HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")


def _resolve_local_day(date_str: Optional[str], tzinfo: timezone) -> date_cls:
    if not date_str:
        return datetime.now(tz=tzinfo).date()
    try:
        parsed = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError as exc:
        raise _invalid_date() from exc
    return parsed.date()


def _select_point_constants(lon: float, lat: float) -> Tuple[np.ndarray, np.ndarray]:
    # v0.3.0 Stage 3 (D9): the forecast point path goes through the same
    # store adapter as /api/tide — schema-agnostic z amplitude/phase.
    if config.adapter is None or config.cons is None or config.gridSz is None:
        raise HTTPException(
            status_code=500,
            detail="Tide data not initialized. Please retry after startup completes.",
        )
    tol = 0.5 * config.gridSz
    try:
        dsub = config.adapter.sel_point(lon, lat, tol, default_tol=True)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Requested point is outside the tide grid coverage.",
        ) from exc

    z_amp, z_ph = config.adapter.amp_ph(dsub, "z")
    # fill masked (TPXO10 flag==2 invalid) to NaN, NOT 0 (round 23 F1)
    z_amp = np.squeeze(np.ma.filled(z_amp, np.nan))
    z_ph = np.squeeze(np.ma.filled(z_ph, np.nan))

    if z_amp.ndim != 1 or z_ph.ndim != 1:
        raise HTTPException(
            status_code=500, detail="Unexpected data shape while extracting constants."
        )
    return z_amp, z_ph


def _build_tide_events(
    times: List[datetime], values: np.ndarray, local_day: date_cls, tzinfo: timezone
) -> List[Dict[str, Any]]:
    if len(times) != len(values):
        raise HTTPException(
            status_code=500, detail="Tide series time/value length mismatch."
        )
    events = []
    for entry in _find_local_extrema(times, values):
        local_dt = entry["time"].astimezone(tzinfo)
        if local_dt.date() == local_day:
            time_iso = _isoformat_seconds(local_dt)
            events.append(
                {
                    "phen": entry["type"],
                    "time": time_iso,
                    "height": round(entry["value"], 2),
                }
            )
    return events


def _find_local_extrema(
    times: List[datetime], values: np.ndarray
) -> List[Dict[str, Any]]:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size < 3:
        return []
    extrema: List[Dict[str, Any]] = []
    for idx in range(1, arr.size - 1):
        prev_v, curr_v, next_v = arr[idx - 1], arr[idx], arr[idx + 1]
        if np.isnan(prev_v) or np.isnan(curr_v) or np.isnan(next_v):
            continue
        kind: Optional[str] = None
        if curr_v > prev_v and curr_v > next_v:
            kind = "HIGH"
        elif curr_v < prev_v and curr_v < next_v:
            kind = "LOW"
        if not kind:
            continue
        refined_time, refined_value = _refine_extremum(
            times[idx - 1], times[idx], times[idx + 1], prev_v, curr_v, next_v
        )
        extrema.append(
            {"type": kind, "time": refined_time, "value": refined_value}
        )
    return extrema


def _refine_extremum(
    prev_time: datetime,
    current_time: datetime,
    next_time: datetime,
    prev_val: float,
    current_val: float,
    next_val: float,
) -> Tuple[datetime, float]:
    denom = prev_val - 2 * current_val + next_val
    if denom == 0:
        return current_time, current_val
    offset_hours = 0.5 * (prev_val - next_val) / denom
    if abs(offset_hours) > 1:
        return current_time, current_val
    refined_time = current_time + timedelta(hours=offset_hours)
    refined_value = current_val - 0.25 * (prev_val - next_val) * offset_hours
    return refined_time, refined_value


def _decimal(value: float) -> str:
    """str(value) without an exponent or negative zero (0.00001, not 1e-05)."""
    return np.format_float_positional(value + 0.0, trim="0")


def _fetch_usno_oneday(
    local_day: date_cls, lat: float, lon: float, tz_param: str, tzinfo: timezone
) -> Tuple[Optional[Astro], str]:
    """The sun/moon data of a day, and "" or why it is missing or incomplete.
    The reason is a fixed text: no exception or URL. Only complete data is kept
    in memory."""
    date_str = local_day.isoformat()
    cache_key = f"{round(lat,4)}:{round(lon,4)}:{date_str}:{tz_param}"
    now = time.time()
    with _usno_lock:
        cached = _usno_cache.get(cache_key)
        if cached and (now - cached[0]) < USNO_CACHE_TTL_SECONDS:
            return cached[1], ""

    params = {"date": date_str, "coords": f"{_decimal(lat)},{_decimal(lon)}", "tz": tz_param}
    try:
        reply = requests.get(USNO_ENDPOINT, params=params, timeout=12)
        reply.raise_for_status()
        payload = reply.json()
    except requests.HTTPError:
        return None, f"USNO status: HTTP {reply.status_code}"
    except ValueError:      # not JSON; before RequestException, as requests' own error is both
        return None, "USNO status: invalid response"
    except requests.RequestException:
        return None, "USNO status: request failed"

    data = _usno_data(payload)
    if data is None:
        return None, "USNO status: invalid response"
    astro, complete = _read_usno(data, local_day, tzinfo)
    if not complete:
        return astro, "USNO status: incomplete data"
    with _usno_lock:
        _usno_cache[cache_key] = (now, astro)
    return astro, ""


def _usno_data(payload: Any) -> Optional[Dict[str, Any]]:
    """properties.data of a reply; None if it is an error or has another shape."""
    if not isinstance(payload, dict) or payload.get("error"):
        return None
    properties = payload.get("properties")
    data = properties.get("data") if isinstance(properties, dict) else None
    return data if isinstance(data, dict) and data else None


def _read_usno(data: Dict[str, Any], local_day: date_cls, tzinfo: timezone) -> Tuple[Astro, bool]:
    """The usable parts, and whether nothing was missing or malformed. An empty
    event list, an event whose time is null (no rise or set), and absent or null
    moon phase fields are complete data."""
    sun, sun_ok = _read_events(data.get("sundata"), local_day, tzinfo)
    moon, moon_ok = _read_events(data.get("moondata"), local_day, tzinfo)
    phase, phase_ok = _read_moon_phase(data, tzinfo)
    return Astro(sun, moon, phase), sun_ok and moon_ok and phase_ok


def _read_events(
    rows: Any, local_day: date_cls, tzinfo: timezone
) -> Tuple[Optional[List[AstroEvent]], bool]:
    if not isinstance(rows, list):
        return None, False
    events: List[AstroEvent] = []
    complete = True
    for row in rows:
        phen = row.get("phen") if isinstance(row, dict) else None
        if not isinstance(phen, str) or not phen or "time" not in row:
            complete = False
        elif row["time"] is not None:
            iso_time = _local_iso(local_day, row["time"], tzinfo)
            if iso_time:
                events.append(AstroEvent(phen=phen, time=iso_time))
            else:
                complete = False
    return events or None, complete


def _read_moon_phase(
    data: Dict[str, Any], tzinfo: timezone
) -> Tuple[Optional[MoonPhase], bool]:
    fields: Dict[str, Any] = {}
    complete = True
    for name in ("curphase", "fracillum"):
        value = data.get(name)
        if isinstance(value, str):
            fields[name] = value
        elif value is not None:
            complete = False
    if data.get("closestphase") is not None:
        closest = _read_closest_phase(data["closestphase"], tzinfo)
        if closest:
            fields["closestphase"] = closest
        else:
            complete = False
    return MoonPhase(**fields) if any(fields.values()) else None, complete


def _read_closest_phase(block: Any, tzinfo: timezone) -> Optional[Dict[str, str]]:
    if not isinstance(block, dict):
        return None
    phase = block.get("phase")
    ymd = [block.get(name) for name in ("year", "month", "day")]
    # USNO sends integers. bool is an int, and int() would accept 2026.9.
    if not isinstance(phase, str) or not phase or any(type(n) is not int for n in ymd):
        return None
    try:
        day = date_cls(*ymd)
    except (ValueError, OverflowError):
        return None
    iso_time = _local_iso(day, block.get("time"), tzinfo)
    return {"time": iso_time, "phase": phase} if iso_time else None


def _local_iso(day: date_cls, clock: Any, tzinfo: timezone) -> Optional[str]:
    """`clock` (HH:MM or HH:MM:SS) on that day, or None if it is not that."""
    match = CLOCK_PATTERN.fullmatch(clock) if isinstance(clock, str) else None
    if not match:
        return None
    hour, minute, second = (int(part or 0) for part in match.groups())
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=tzinfo).isoformat()


def _isoformat_seconds(dt: datetime) -> str:
    micro = dt.microsecond
    if micro >= 500000:
        dt = dt + timedelta(seconds=1)
    return dt.replace(microsecond=0).isoformat()


__all__ = ["forecast_router"]
