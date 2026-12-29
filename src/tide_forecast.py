from __future__ import annotations

import re
import threading
import time
from datetime import date as date_cls, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests
from fastapi import APIRouter, HTTPException, Query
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
TZ_PATTERN = re.compile(r"([+-]?)(\d{1,2}):([0-5]\d)")
TZ_MINUTES = (-12 * 60, 14 * 60)

forecast_router = APIRouter(tags=["Tide"])
_usno_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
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
        description="Timezone offset, e.g. +08:00, -05:30, 8, -8. Defaults to UTC.",
        json_schema_extra={"example": "+08:00"},
    ),
):
    """
    Return tide HIGH/LOW events plus sun/moon rise/set and phases for a single local day.

    Sun/moon data courtesy of the U.S. Navy Astronomical Applications Dept. (USNO API: https://aa.usno.navy.mil/data/api).

    #### Usage
    * e.g. `/api/tide/forecast?lon=123.442&lat=25.086&date=2025-01-11&tz=%2B08:00`
    * Equivalent longitudes, such as 270 and -90, give the same forecast; `meta.lon` is the longitude as given.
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

    usno_payload, usno_status = _fetch_usno_oneday(
        local_day.isoformat(), lat, _signed_longitude(lon), tz_request
    )
    moon_events: Optional[List[AstroEvent]] = None
    sun_events: Optional[List[AstroEvent]] = None
    moon_phase: Optional[MoonPhase] = None

    if usno_payload:
        props = usno_payload.get("properties", {})
        data = props.get("data", {})
        moon_events = _extract_astro_events(
            data.get("moondata"), local_day, tzinfo
        )
        sun_events = _extract_astro_events(data.get("sundata"), local_day, tzinfo)
        moon_phase = _extract_moon_phase(data, tzinfo)

    response = {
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
                "moonphase": moon_phase,
                "moon": moon_events,
                "sun": sun_events,
                "tide": tide_events,
            }
        ],
    }
    return response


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
        minutes_exact = 0.0
    elif match:
        minutes_exact = int(match.group(2)) * 60.0 + int(match.group(3))
        if match.group(1) == "-":
            minutes_exact = -minutes_exact
    else:
        try:
            minutes_exact = float(tz_text) * 60
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid tz format. Use ±HH:MM or numeric hours.",
            ) from exc
    # Before rounding, and false for nan.
    if not TZ_MINUTES[0] <= minutes_exact <= TZ_MINUTES[1]:
        raise HTTPException(
            status_code=400,
            detail="Invalid tz. It must be between -12:00 and +14:00.",
        )

    minutes_total = round(minutes_exact)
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
    date_str: str, lat: float, lon: float, tz_param: str
) -> Tuple[Optional[Dict[str, Any]], str]:
    cache_key = f"{round(lat,4)}:{round(lon,4)}:{date_str}:{tz_param}"
    now = time.time()
    with _usno_lock:
        cached = _usno_cache.get(cache_key)
        if cached and (now - cached[0]) < USNO_CACHE_TTL_SECONDS:
            return cached[1], ""

    params = {"date": date_str, "coords": f"{_decimal(lat)},{_decimal(lon)}", "tz": tz_param}
    try:
        response = requests.get(USNO_ENDPOINT, params=params, timeout=12)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        return None, f"USNO status: {exc}"
    except ValueError as exc:
        return None, f"USNO status: invalid JSON ({exc})"

    with _usno_lock:
        _usno_cache[cache_key] = (now, payload)
    return payload, ""


def _extract_astro_events(
    rows: Optional[List[Dict[str, Any]]],
    local_day: date_cls,
    tzinfo: timezone,
) -> Optional[List[AstroEvent]]:
    if not rows:
        return None
    events: List[AstroEvent] = []
    for row in rows:
        iso_time = _assemble_local_iso(local_day, row.get("time"), tzinfo)
        if iso_time:
            events.append(AstroEvent(phen=row.get("phen", ""), time=iso_time))
    return events or None


def _extract_moon_phase(
    data_block: Dict[str, Any], tzinfo: timezone
) -> Optional[MoonPhase]:
    curphase = data_block.get("curphase")
    fracillum = data_block.get("fracillum")
    closest = data_block.get("closestphase")
    cp_out: Optional[Dict[str, str]] = None

    if closest and closest.get("time"):
        cp_time = _assemble_phase_iso(closest, tzinfo)
        if cp_time:
            cp_out = {"time": cp_time, "phase": closest.get("phase")}

    if not any([cp_out, curphase, fracillum]):
        return None
    return MoonPhase(closestphase=cp_out, curphase=curphase, fracillum=fracillum)


def _assemble_local_iso(
    base_date: date_cls, hhmmss: Optional[str], tzinfo: timezone
) -> Optional[str]:
    if not hhmmss:
        return None
    token = hhmmss.strip()
    if not token or not token[0].isdigit():
        return None
    parts = token.split(":")
    if len(parts) < 2:
        return None
    hour = int(parts[0])
    minute = int(parts[1])
    second = int(parts[2]) if len(parts) > 2 else 0
    try:
        local_dt = datetime(
            base_date.year,
            base_date.month,
            base_date.day,
            hour,
            minute,
            second,
            tzinfo=tzinfo,
        )
    except ValueError:
        return None
    return local_dt.isoformat()


def _assemble_phase_iso(
    phase_block: Dict[str, Any], tzinfo: timezone
) -> Optional[str]:
    try:
        year = int(phase_block.get("year"))
        month = int(phase_block.get("month"))
        day = int(phase_block.get("day"))
    except (TypeError, ValueError):
        return None
    hhmm = phase_block.get("time")
    if not hhmm:
        return None
    try:
        phase_date = date_cls(year, month, day)
    except ValueError:
        return None
    return _assemble_local_iso(phase_date, hhmm, tzinfo)


def _isoformat_seconds(dt: datetime) -> str:
    micro = dt.microsecond
    if micro >= 500000:
        dt = dt + timedelta(seconds=1)
    return dt.replace(microsecond=0).isoformat()


__all__ = ["forecast_router"]
