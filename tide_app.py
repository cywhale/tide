import json
import math
import xarray as xr
import pandas as pd
import numpy as np
import polars as pl
from fastapi import FastAPI, status, Query, HTTPException, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, ORJSONResponse
from fastapi.encoders import jsonable_encoder
from contextlib import asynccontextmanager
from typing import Optional
from datetime import datetime, timedelta, timezone
from src.model_utils import get_tide_time, get_tide_series, get_tide_map, parse_query_time, query_span
import src.config as config
from src import store_adapter
from src.store_adapter import COORDINATE_ERROR, bbox_arc, get_zarr_path, valid_lonlat
from src.query_planner import plan_bbox, get_max_bbox_cells, BboxCapError, EmptyBboxError
from src.tide_forecast import NO_STORE, forecast_router


def generate_custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="ODB Tide API",
        version="1.1.0",
        description=('Open API to query TPXO global tide models (TPXO10-atlas-v2), compiled by ODB. Reference: Egbert, Gary D., and Svetlana Y. Erofeeva. "Efficient inverse modeling of barotropic ocean tides." Journal of Atmospheric and Oceanic Technology 19.2 (2002): 183-204.\n' +
                     '* The tide model predictions provided by this API are for reference purposes only and are intended to serve as a preliminary resource, not to be considered as definitive for scientific research or risk assessment. Users should understand that no legal liability or responsibility is assumed by the provider of this API for any decisions made based on reliance on this data. Users should conduct their own independent analysis and verification before relying on the data.\n' +
                     '* 本API提供的模型預測數據僅供參考之用，旨在做為初步的資訊來源，而不應被視為科學研究或風險評估的決定性依據。使用者須理解，對於依賴這些數據所做出的任何決策，本API提供者不承擔任何法律責任或義務。使用者在依賴這些數據前，應進行獨立分析和驗證。\n' +
                     '* Parts of this API utilize functions provided by pyTMD (https://github.com/tsutterley/pyTMD). We acknowledge and thank the original authors for their contributions.'),
        routes=app.routes,
    )
    openapi_schema["servers"] = [
        {
            "url": "https://eco.odb.ntu.edu.tw"
        }
    ]
    app.openapi_schema = openapi_schema
    return app.openapi_schema


# @app.on_event("startup")
# async def startup():
@asynccontextmanager
async def lifespan(app: FastAPI):
    # v0.3.0 Stage 3 (D9): open via the schema-keyed store adapter; the
    # store is resolved by TIDE_ZARR_PATH (default data/tpxo10.zarr) so a
    # rollback to data/tpxo9.zarr is a single env change + restart.
    config.adapter = store_adapter.open_store(get_zarr_path())
    config.dz = config.adapter.ds           # coords/metadata access
    config.gridSz = 1/30
    config.timeLimit = 30
    config.LON_RANGE_LIMIT = 45
    config.LAT_RANGE_LIMIT = 45
    config.AREA_LIMIT = config.LON_RANGE_LIMIT * config.LAT_RANGE_LIMIT
    config.cons = np.asarray(config.adapter.constituents)
    config.MAX_BBOX_CELLS = get_max_bbox_cells()
    yield
    # below code to execute when app is shutting down
    config.adapter.ds.close()


app = FastAPI(lifespan=lifespan, docs_url=None, default_response_class=ORJSONResponse)
app.include_router(forecast_router)


@app.get("/api/swagger/tide/openapi.json", include_in_schema=False)
async def custom_openapi():
    return JSONResponse(
        generate_custom_openapi(),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/swagger/tide", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url="/api/swagger/tide/openapi.json?v=1.1.0",
        title=app.title
    )


### Global variables: config.py ###

def check_lonlat(lon, lat):
    """HTTP 400 unless all are finite and in range: longitude [-180, 360],
    latitude [-90, 90]. Nothing is clipped."""
    if not valid_lonlat(lon, lat):
        raise HTTPException(status_code=400, detail=COORDINATE_ERROR)


def resolve_tolerance(tol):
    """(tolerance in degrees, whether it is the default). Half a grid cell
    unless the user gave a positive value, which is capped at 0.25 degree."""
    if tol is None or tol <= 0:
        return 0.5*config.gridSz, True
    return min(tol, 7.5*config.gridSz), False


# One box can be written as lon0=-0.1 or lon0=359.9. Coordinates are doubles of
# at most 360 (arcs: 540), so the two widths can differ by up to 1.5e-13 degree
# of rounding and fall on either side of a limit. 1e-12 degree (0.1 micrometre)
# is above that and far below any difference a user can mean.
BBOX_EPS = 1e-12


def below_one_cell(width, height):
    """Whether a bbox is a point: less than one cell in both directions."""
    limit = config.gridSz - BBOX_EPS
    return width < limit and height < limit


def over_area_limit(width, height):
    """Whether a bbox is cut: more than 45 degrees in both directions, or more
    than 2025 square degrees. Exactly at a limit is not over it. An error of
    BBOX_EPS in both sides changes the area by BBOX_EPS * (width + height)."""
    return ((width > config.LON_RANGE_LIMIT + BBOX_EPS and height > config.LAT_RANGE_LIMIT + BBOX_EPS)
            or width * height > config.AREA_LIMIT + BBOX_EPS * (width + height))


def tide_to_output(tide, lon, lat, dtime, variables, mode="time", absmax=-1):
    # Check if tide is all NaN values
    if all(np.all(np.isnan(np.array(tide[var])) if isinstance(tide[var], list) else np.isnan(tide[var])) for var in variables):
        # Return an empty JSON response
        #if format == 'list':
        return {}
        #return pl.DataFrame({})

    # Generate longitude and latitude grids
    longitude, latitude = np.meshgrid(lon, lat)

    # Flatten the longitude and latitude grids
    longitude_flat = longitude.ravel()
    mask = longitude_flat > 180
    longitude_flat = np.where(mask, longitude_flat - 360, longitude_flat)
    latitude_flat = latitude.ravel().tolist()

    out_dict = {
        'longitude': longitude_flat.tolist(),
        'latitude': latitude_flat,
        'time': dtime if 'time' in mode else [dtime[0]]
    }

    # Initialize a set to store valid indices
    if 'time' in mode:
        valid_indices = set(range(len(dtime)))
        var_rechk = ['time'] + variables
    else:
        valid_indices = set(range(len(longitude_flat)))
        var_rechk = ['longitude', 'latitude'] + variables

    # Iterate through variables
    invalid_indices = set()
    for var in variables:
        if var in tide:
            if var == 'z' and 'time' not in mode:
                var_data = tide[var] * 100.0  # map z is m; API returns cm
            else:
                var_data = tide[var]

            # Find indices of NaN, -Inf, Inf, and 0 values
            invalid_indices |= set(np.where(np.isnan(var_data) | np.isinf(var_data) | (var_data == 0) | (np.abs(var_data) > absmax))[0])
            out_dict[var] = var_data.tolist()

    # Convert valid indices back to a sorted list
    valid_indices = sorted(valid_indices - invalid_indices)

    for var in var_rechk:
        # Filter var based on valid indices
        out_dict[var] = [out_dict[var][i] for i in valid_indices]

    # Apply flow_trunc truncation for output_mode="map" and special mode="flow_trunc"
    if 'truncate' in mode: # allow both 'time' and 'map' all has truncate mode
        # Truncate longitude and latitude to 5 decimal places
        out_dict['longitude'] = [round(x, 5) for x in out_dict['longitude']]
        out_dict['latitude'] = [round(x, 5) for x in out_dict['latitude']]

        # Truncate tide values to 3 decimal places
        for var in variables:
            if var in out_dict:
                out_dict[var] = [round(x, 3) if x is not None else None for x in out_dict[var]]

    return out_dict
    # Convert the dictionary to a Polars DataFrame
    # df = pl.DataFrame(out_dict)
    # return df


def _ordered_valid_tokens(text: str, allowed) -> list:
    """Parse comma-separated tokens, preserving order and de-duplicating."""
    out = []
    seen = set()
    allowed_set = set(allowed)
    for token in text.split(','):
        token = token.strip()
        if token in allowed_set and token not in seen:
            out.append(token)
            seen.add(token)
    return out


def query_times(start: Optional[str], end: Optional[str]):
    """The first and last time of a query, and whether its reply may be cached:
    only if both are fixed moments. Both use the same current time."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    def parse(name, text):
        try:
            return parse_query_time(text, now)
        except (ValueError, OverflowError) as exc:
            raise invalid(name) from exc

    def invalid(name):
        return HTTPException(status_code=400, detail=f"Invalid {name} datetime format")

    first, fixed = (pd.Timestamp(now), False) if start is None else parse("start", start)
    if end is None:
        return first, first, fixed
    last, end_fixed = parse("end", end)
    try:
        span = query_span(first, last, timedelta(days=config.timeLimit))
    except (ValueError, OverflowError) as exc:      # the later one does not fit; see query_span()
        raise invalid("start" if first.value > last.value else "end") from exc
    return *span, fixed and end_fixed


def _query_example(value):
    return {"example": value}


def _bad_request(description, example):
    """OpenAPI metadata only: documents the HTTP 400 replies of an endpoint."""
    return {400: {"description": description, "content": {"application/json": {"example": example}}}}


@app.get("/api/tide", tags=["Tide"], summary="Query tide height and tidal current",
         responses=_bad_request(
             "Invalid coordinates, bbox longitudes, dates, `append`, or `constituent`; a point with no grid cell "
             "within `tol`; or a bbox that selects no cells or exceeds the cell cap.",
             {"detail": COORDINATE_ERROR}))
async def get_tide(
    lon0: float = Query(...,
                        description="Longitude of a point or the first bbox endpoint, in [-180, 180] or [0, 360].",
                        json_schema_extra=_query_example(-157.86453)),
    lat0: float = Query(..., description="Latitude of a point or the first bbox endpoint, in [-90, 90].",
                        json_schema_extra=_query_example(21.303333)),
    lon1: Optional[float] = Query(
        None, description="Longitude of the second bbox endpoint, using the same convention as lon0."),
    lat1: Optional[float] = Query(
        None, description="Latitude of the second bbox endpoint, in [-90, 90]."),
    start: Optional[str] = Query(
        None, description="Start datetime (UTC). If omitted, the current time is used.",
        json_schema_extra=_query_example("2023-07-25T00:00:00")),
    end: Optional[str] = Query(
        None, description="End datetime (UTC). Point time series are limited to 30 days.",
        json_schema_extra=_query_example("2023-07-26T00:00:00")),
    sample: Optional[int] = Query(
        None,
        description="Grid sampling stride for bbox queries. Default: 5. sample=1 returns every selected grid cell."),
    mode: Optional[str] = Query(
        None,
        description="Optional comma-separated modes. `truncate` rounds lon/lat to 5 decimals and values to 3 decimals. `nearest` is accepted for compatibility and has no effect: point queries always use the nearest grid cell.",
        json_schema_extra=_query_example("truncate")),
    tol: Optional[float] = Query(
        None,
        description="Nearest-point tolerance in degrees. Default: half a grid cell. Maximum: 0.25."),
    append: Optional[str] = Query(
        None, description="Comma-separated fields. Default `z`. Allowed fields: z,u,v. Invalid/missing model cells are omitted; all-missing requests return {}.",
        json_schema_extra=_query_example("z")),
    constituent: Optional[str] = Query(
        None,
        description="Comma-separated harmonic constituents. If omitted, all 15 constituents are used. Allowed: q1,o1,p1,k1,n2,m2,s1,s2,k2,m4,ms4,mn4,2n2,mf,mm. See also: https://www.tpxo.net/global")
):
    """
    Query tide from the TPXO global tide model (TPXO10-atlas-v2 by default) by longitude/latitude/date (in JSON).

    #### Usage
    * One-point tide height (<= 30 days, hourly): `/api/tide?lon0=-157.86453&lat0=21.303333&start=2023-07-25&end=2023-07-26`
    * Small bbox map: `/api/tide?lon0=-158.2&lon1=-157.6&lat0=21.0&lat1=21.6&start=2023-07-25T00:00:00&sample=5`
    * Units: z tide height is cm; u and v tidal-current components are cm/s.

    #### Times
    * A time without an offset is UTC. `Z` and offsets are converted: `2026-12-29T14:10%2B08:00` is 06:10 UTC. In a URL, write the `+` of an offset as `%2B`. Output times have the offset of the earlier of `start` and `end`.
    * A series has a value every hour from the earlier time, minutes and seconds included (06:10, 07:10, ...), up to the later one or 30 days (721 values). A bbox has only the earlier time.
    * `now`, `today`, and an omitted `start` are the current time; a time of day alone is on the current UTC date.
    * An illegal offset, a zone name other than `UTC`, `GMT`, and `Z` (`CST`, `GMT+8`), or more than one offset returns HTTP 400, as does a datetime outside the supported range. In JavaScript, use `Date.toISOString()`.

    #### Longitudes and bounding boxes
    * Longitudes may be in [-180, 180] or [0, 360]. Output longitudes are the model grid in (-180, 180].
    * A bbox needs both `lon1` and `lat1`. Without both, or if it is under one grid cell in both directions, the query is the point `lon0`, `lat0`.
    * If `lon0` < `lon1`, the bbox runs eastward as given, however wide: -170 to 170 is 340 degrees.
    * If `lon0` > `lon1`, it is the shorter way between them: 125 to 120 is the same as 120 to 125, 350 to 10 is 20 degrees across 0, and 170 to -170 is 20 degrees across 180. Exactly 180 degrees apart, it runs from the smaller to the larger value.
    * Full circle: 0 to 360 or -180 to 180. The reverse returns HTTP 400, as does mixing the conventions (one longitude below 0 and the other above 180).
    * A bbox over 45 degrees in both directions, or over 2025 square degrees, is cut to at most 45 degrees east and north of its southwest corner. Its width is measured along the way described above; the full circle is no exception.
    * Large maps are capped at MAX_BBOX_CELLS (default 500000), counted after applying `sample`.
    """

    if append is None:
        append = 'z'

    variables = list(set([var.strip() for var in append.split(
        ',') if var.strip() in ['z', 'u', 'v']]))
    if not variables:
        raise HTTPException(
            status_code=400, detail="Invalid variable(s). Allowed variables are 'z', 'u', 'v'")
    variables.sort()  # in-place sort not return anything

    if constituent is None:
        cons = config.cons
    else:
        cons = _ordered_valid_tokens(constituent, config.cons)
        if not cons:
            raise HTTPException(
                status_code=400, detail="Invalid constituents. Allowed constituents are 'q1','o1','p1','k1','n2','m2','s1','s2','k2','m4','ms4','mn4','2n2','mf','mm'")

    start_date, end_date, cacheable = query_times(start, end)

    if sample is None or sample <= 0:
        sample = 5

    output_mode = 'time'
    if mode is None:
        mode = 'list'

    check_lonlat([lon0] if lon1 is None else [lon0, lon1],
                 [lat0] if lat1 is None else [lat0, lat1])

    try:
        # A bbox under one cell in both directions is a point: its longitudes
        # are resolved first, so 179.99 to -179.99 is 0.02 degrees wide.
        is_point = lon1 is None or lat1 is None
        if not is_point:
            west, east = bbox_arc(lon0, lon1)
            is_point = below_one_cell(east - west, abs(lat1 - lat0))

        if is_point:
            # Only one point: hourly, limited by query_times()
            tide_time, dtime = get_tide_time(start_date, end_date)
            tol, default_tol = resolve_tolerance(tol)

            # v0.3.0 Stage 3: nearest-point selection + per-variable hc via
            # the adapter; the prediction core (get_tide_series) is unchanged.
            try:
                dsub = config.adapter.sel_point(
                    lon0, lat0, tol, constituents=cons, default_tol=default_tol)
            except KeyError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Requested point is outside the tide grid coverage.") from exc
            glon = np.atleast_1d(dsub[config.adapter.lon_name].values)
            glat = np.atleast_1d(dsub[config.adapter.lat_name].values)

            tide = {}
            for var in variables:
                unit = 'cm' if var == 'z' else ''
                amp, ph = config.adapter.amp_ph(dsub, var)
                # fill masked (TPXO10 flag==2 invalid) to NaN, NOT 0, so the
                # prediction core treats it as missing (round 23 F1).
                ts = get_tide_series(np.ma.filled(amp, np.nan),
                                     np.ma.filled(ph, np.nan),
                                     cons, tide_time, format="netcdf",
                                     unit=unit, drop_mask=True)
                tide[var] = ts
        else:
            # Bounding box
            if lat1 < lat0:
                lat0, lat1 = lat1, lat0
            lon0, lon1 = west, east

            # The width is that of the arc, which may cross 0 or 180: east can
            # exceed 360, and -180..180 and 0..360 are the full circle.
            if over_area_limit(lon1 - lon0, lat1 - lat0):
                lon1 = min(lon1, lon0 + config.LON_RANGE_LIMIT)
                lat1 = min(lat1, lat0 + config.LAT_RANGE_LIMIT)

            # v0.3.0 Stage 3: the unified planner is the ONLY bbox/map path.
            # It resolves the post-halo/post-sample indices from coordinates
            # (across the 0/360 seam where needed), enforces MAX_BBOX_CELLS
            # BEFORE any materialization, and rejects an empty selection —
            # both as HTTP 400.
            try:
                dsub, _cells = plan_bbox(
                    config.adapter, lon0, lon1, lat0, lat1, sample,
                    constituents=cons, halo=0.5*config.gridSz,
                    max_cells=config.MAX_BBOX_CELLS)
            except (BboxCapError, EmptyBboxError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            glon, glat = config.adapter.coord_values(dsub)
            # if not single-pont mode, only allow one datetime moment
            tide_time, dtime = get_tide_time(start_date, start_date)
            tide = get_tide_map(config.adapter, dsub, tide_time,
                                format='netcdf', type=variables, drop_dim=True)
            output_mode = 'map'

        #if mode is None or mode != 'row':
        #print(tide)
        out = tide_to_output(tide, glon, glat, dtime, variables,
                             # allow both 'map' and 'time' mode can have truncate mode, 202504
                             output_mode + ',truncate' if 'truncate' in mode else output_mode,
                             # output_mode + ',truncate' if 'truncate' in mode and output_mode == 'map' else output_mode,
                             absmax=10000.0)
        return ORJSONResponse(content=jsonable_encoder(out), headers=None if cacheable else NO_STORE)
        #else:
        #    out = tide_to_output(tide, dsub.coords['lon'].values, dsub.coords['lat'].values, variables, 'dataframe')
        #    return ORJSONResponse(content=out.to_dicts())

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def numarr_query_validator(qry):
    if ',' in qry:
        try:
            out = np.array([float(x.strip()) for x in qry.split(',')])
            return (out)
        except ValueError:
            return ("Format Error")
    else:
        try:
            out = np.array([float(qry.strip())])
            return (out)
        except ValueError:
            return ("Format Error")


# Fixed body for every rejected jsonsrc: it never echoes the input.
JSONSRC_ERROR = {"Error": "Invalid jsonsrc. Expected inline JSON with longitude and latitude arrays."}
JSONSRC_MAX_BYTES = 8192    # UTF-8 bytes, after URL decoding
JSONSRC_MAX_POINTS = 256


def _json_object(pairs):
    keys = [key for key, _ in pairs]
    if keys.count("longitude") > 1 or keys.count("latitude") > 1:
        raise ValueError("ambiguous coordinates")
    return dict(pairs)


def _json_constant(name):
    raise ValueError(f"{name} is not JSON")


def _finite_floats(values):
    out = []
    for value in values:
        if type(value) not in (int, float):     # bool is an int subclass
            raise ValueError("coordinate is not a number")
        try:
            value = float(value)
        except OverflowError:
            raise ValueError("coordinate is out of range") from None
        if not math.isfinite(value):            # e.g. 1e400
            raise ValueError("coordinate is not finite")
        out.append(value)
    return np.array(out)


def parse_jsonsrc(text: str):
    """(lon, lat) float arrays in degrees from an inline JSON object with
    equal-length `longitude` and `latitude` arrays; other keys are ignored.
    Raises ValueError for anything else. Never fetches: a URL is not JSON."""
    if len(text.encode("utf-8")) > JSONSRC_MAX_BYTES:
        raise ValueError("too long")
    try:
        obj = json.loads(text, object_pairs_hook=_json_object, parse_constant=_json_constant)
    except RecursionError:
        raise ValueError("nested too deeply") from None
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    lon, lat = obj.get("longitude"), obj.get("latitude")
    if not (isinstance(lon, list) and isinstance(lat, list)):
        raise ValueError("longitude and latitude must be arrays")
    if not 0 < len(lon) == len(lat) <= JSONSRC_MAX_POINTS:
        raise ValueError("bad number of points")
    return _finite_floats(lon), _finite_floats(lat)


#def custom_encoder(obj):
#    if isinstance(obj, np.ndarray):
#        return obj.tolist()  # Convert NumPy arrays to Python lists
#    elif isinstance(obj, np.generic):
#        return np.asscalar(obj)
#    else:
#        return obj
def custom_encoder(obj):
    if isinstance(obj, (int, float, bool, str, type(None))):
        return obj  # Basic types are already JSON serializable
    elif isinstance(obj, np.ndarray):
        return obj.tolist()  # Convert NumPy arrays to Python lists
    elif isinstance(obj, np.generic):
        return np.asscalar(obj)
    elif isinstance(obj, dict):
        # Recursively encode values in dictionaries
        return {key: custom_encoder(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        # Recursively encode elements in lists or tuples
        return [custom_encoder(item) for item in obj]
    else:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

""" ---- wide format ----
def const_to_output(data_dict): #, data_var='amp'):
    # Initialize an empty DataFrame with longitude and latitude columns
    #if data_var == 'amp':
    #    varx = 'amplitude'
    #elif data_var == 'ph':
    #    varx = 'phase'
    #else:
    #    varx = 'hc_real'
    columns = ['longitude', 'latitude']
    df = pd.DataFrame(columns=columns)

    # Iterate through data_dict and dynamically append columns based on keys
    for data in data_dict: #enumerate(data_dict): #[varx]):
        # Extract longitude and latitude
        longitude = data['longitude'] #[idx]
        latitude = data['latitude'] #[idx]
        row_dict = {'longitude': longitude, 'latitude': latitude}

        # Iterate through amp, ph, hc_real, and hc_imag keys in data_dict
        for key in data.keys():
            if key != 'longitude' and key != 'latitude':
                for constituent_type, value in data[key].items():
                    constituent, data_type = constituent_type.split('_')
                    col_name = f"{key}_{constituent}_{data_type}"
                    row_dict[col_name] = value

        df = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)

    return df
"""
def data_to_wide(df, mode):
    # df = df.dropna().reset_index(drop=True)
    # print(df['longitude'].apply(type).unique())
    if 'onlyOnePt' in mode:
        df['value'] = df['value'].apply(lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x)

    wide_format = df.pivot_table(index=['longitude', 'latitude', 'grid_lon', 'grid_lat', 'type'],
                                 columns=['constituents', 'variable'],
                                 values='value').reset_index()
    #if 'uppercase' in mode:
    #    col_names = ['longitude', 'latitude', 'type'] + \
    #                [f"{c[0].upper()}_{c[1]}"for c in wide_format.columns[3:]]
    #else:
    col_names = ['longitude', 'latitude', 'grid_lon', 'grid_lat', 'type'] + \
                [f"{c[0]}_{c[1]}"for c in wide_format.columns[5:]]

    wide_format.columns = col_names
    return wide_format

def const_to_output(data_dict, mode):
    data_list = []

    for data in data_dict:
        longitude = data['longitude']
        latitude = data['latitude']

        for key in data.keys():
            if key != 'longitude' and key != 'latitude':
                for constituent_type, value in data[key].items():
                    constituent, data_type = constituent_type.split('_')
                    row_dict = {
                        'longitude': longitude,
                        'latitude': latitude,
                        'variable': key,
                        'constituents': constituent,
                        'type': data_type,
                        'value': value  # Store the value
                    }
                    data_list.append(row_dict)

    df = pd.DataFrame(data_list)
    if 'long' in mode:
        return df

    return data_to_wide(df, mode)


def const_to_output_vec(data_dict, mode):
    data_list = []
    lon_values = data_dict['longitude']
    lat_values = data_dict['latitude']

    # Extract keys that are not 'longitude' or 'latitude'
    other_keys = [key for key in data_dict.keys() if key not in ['longitude', 'latitude', 'grid_lon', 'grid_lat']]

    for idx, (longitude, latitude) in enumerate(zip(lon_values, lat_values)):
        for key in other_keys:
            data_type, constituent, var_type = key.split('_')
            value = data_dict[key][idx]
            row_dict = {
                'longitude': longitude,
                'latitude': latitude,
                'grid_lon': data_dict['grid_lon'][idx],
                'grid_lat': data_dict['grid_lat'][idx],
                'variable': var_type,  # Extracting the variable type (amp, ph, etc.) from the key
                'constituents': constituent,
                'type': data_type,  # Extracting the type (u, v, etc.) from the key
                'value': value  # Store the value
            }
            data_list.append(row_dict)

    df = pd.DataFrame(data_list)
    if 'long' in mode:
        return df

    return data_to_wide(df, mode)


def get_constituent_vec(
        adapter, dsub, loni, lati, vars=['amp', 'ph'],
        constituent=['q1', 'o1', 'p1', 'k1', 'n2', 'm2', 's1', 's2', 'k2', 'm4', 'ms4', 'mn4', '2n2', 'mf', 'mm'],
        type=['u', 'v']):
    # v0.3.0 Stage 3: amp/ph (and hc real/imag) come from the adapter in
    # the store's native units, so the response is schema-agnostic.
    out = {'longitude': loni.tolist(),
           'latitude': lati.tolist(),
           'grid_lon': np.asarray(dsub[adapter.lon_name].values).tolist(),
           'grid_lat': np.asarray(dsub[adapter.lat_name].values).tolist()}

    for TYPE in type:
        amp_all, ph_all = adapter.amp_ph(dsub, TYPE)   # (npoints, nc) masked
        hc_all = adapter.hc(dsub, TYPE) if 'hc' in vars else None
        for idx, const in enumerate(constituent):
            key = f"{TYPE}_{const}"
            # fill masked (TPXO10 flag==2 invalid) to NaN -> null in JSON,
            # never 0 (round 23 F1).
            if 'amp' in vars:
                out[key+"_amp"] = np.ma.filled(amp_all[..., idx], np.nan).tolist()
            if 'ph' in vars:
                out[key+"_ph"] = np.ma.filled(ph_all[..., idx], np.nan).tolist()
            if 'hc' in vars:
                hc = np.ma.filled(hc_all[..., idx], np.nan + 1j*np.nan)
                out[key+"_real"] = np.asarray(hc.real).tolist()
                out[key+"_imag"] = np.asarray(hc.imag).tolist()
    return out


def get_constituent(adapter, dsub, lon, lat, vars=['amp', 'ph'],
                    constituent=['q1', 'o1', 'p1', 'k1', 'n2', 'm2', 's1', 's2', 'k2', 'm4', 'ms4', 'mn4', '2n2', 'mf', 'mm'],
                    type=['u', 'v']):
    # v0.3.0 Stage 3: legacy single-point constituent helper (currently
    # unused by the endpoint, which uses get_constituent_vec); migrated to
    # the adapter so no schema-specific variable names remain. `dsub` is an
    # adapter point selection already filtered to `constituent`.
    amplitudes = {}
    phase = {}
    imag = {}
    real = {}
    out = {}
    lon = lon-360 if lon > 180 else lon
    out['longitude'] = lon
    out['latitude'] = lat
    if not vars:
        vars = ['amp', 'ph']

    for TYPE in type:
        amp_all, ph_all = adapter.amp_ph(dsub, TYPE)
        hc_all = adapter.hc(dsub, TYPE)
        for idx, const in enumerate(constituent):
            key = f"{const}_{TYPE}"
            amplitudes[key] = float(np.ma.filled(amp_all[..., idx], np.nan).ravel())
            phase[key] = float(np.ma.filled(ph_all[..., idx], np.nan).ravel())
            hc = np.ma.filled(hc_all[..., idx], np.nan + 1j*np.nan)
            imag[key] = float(np.asarray(hc.imag).ravel())
            real[key] = float(np.asarray(hc.real).ravel())

    if 'amp' in vars:
        out["amp"] = amplitudes

    if 'ph' in vars:
        out["ph"] = phase

    if 'hc' in vars:
        out["real"] = real
        out["imag"] = imag

    return out


@app.get("/api/tide/const", tags=["Tide"], summary="Get harmonic constituents of the TPXO model",
         responses=_bad_request(
             "Missing, malformed, or unequal `lon`/`lat` lists, or an invalid `jsonsrc`: `{\"Error\": ...}`. "
             "Invalid coordinates, `append`, or `constituent`, or a point with no grid cell within `tol`: "
             "`{\"detail\": ...}`.",
             JSONSRC_ERROR))
async def get_tide_const(
    request: Request,
    lon: Optional[str] = Query(
            None,
            description="Comma-separated longitudes in [-180, 180] or [0, 360].",
            json_schema_extra=_query_example("-157.86453,-70.9137")),
    lat: Optional[str] = Query(
            None,
            description="Comma-separated latitudes in [-90, 90].",
            json_schema_extra=_query_example("21.303333,41.6212")),
    mode: Optional[str] = Query(
        None,
        description="Optional modes: default/list returns a column-oriented object; row returns row records; long returns long-format records; object returns the raw column object.",
        json_schema_extra=_query_example("row")),
    tol: Optional[float] = Query(
        None,
        description="Nearest-point tolerance in degrees. Default: half a grid cell. Maximum: 0.25."),
    append: Optional[str] = Query(
        None, description="Comma-separated fields. Default `z`. Allowed fields: z,u,v. z constants are tide height; u/v constants are current components.",
        json_schema_extra=_query_example("z,u,v")),
    constituent: Optional[str] = Query(
        None,
        description="Comma-separated harmonic constituents. If omitted, all 15 constituents are returned. Allowed: q1,o1,p1,k1,n2,m2,s1,s2,k2,m4,ms4,mn4,2n2,mf,mm. See also: https://www.tpxo.net/global",
        json_schema_extra=_query_example("m2,k1")),
    complex: Optional[str] = Query(
        None, description="Comma-separated output components. Default amp,ph. Allowed: amp, ph, hc. hc returns real/imag columns.",
        json_schema_extra=_query_example("amp,ph")),
    jsonsrc: Optional[str] = Query(
        None,
        description="Inline JSON with longitude and latitude arrays. Remote URLs are not accepted.")
):
    """
    Query harmonic constituents from the TPXO global tide model (TPXO10-atlas-v2 by default) by longitude/latitude.

    #### Usage
    * `/api/tide/const?lon=-157.86453,-70.9137&lat=21.303333,41.6212&constituent=m2,k1&complex=amp,ph&append=z,u,v&mode=row`
    * Give the points either as `lon` and `lat`, paired in order and equal in number, or as a non-empty `jsonsrc`, which is then used instead of `lon`/`lat`.
    * `jsonsrc` is inline JSON with `longitude` and `latitude` arrays of equal length, e.g. `{"longitude":[122.36,122.47],"latitude":[25.02,24.82]}` (URL-encoded): at most 256 points and 8192 bytes after URL decoding. Remote URLs are not accepted.
    * Longitudes may be in [-180, 180] or [0, 360]: 270 is the same as -90, and 360 as 0.
    * `longitude`/`latitude` are returned as given; `grid_lon`/`grid_lat` are the selected model grid cell, with `grid_lon` in [0, 360].
    """
    if len(request.query_params.getlist("jsonsrc")) > 1:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=JSONSRC_ERROR)

    if jsonsrc:
        try:
            loni, lati = parse_jsonsrc(jsonsrc)
        except ValueError:
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=JSONSRC_ERROR)
    elif lon and lat:
        loni = numarr_query_validator(lon)
        lati = numarr_query_validator(lat)

        if isinstance(loni, str) or isinstance(lati, str):
            return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                                content=jsonable_encoder({"Error": "Check your input format should be comma-separated values"}))
    else:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content={"Error": "Both 'lon' and 'lat' parameters must be provided, otherwise use 'jsonsrc' as input"})

    if len(loni) != len(lati):
        # config.dz.close()
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST,
                            content=jsonable_encoder({"Error": "Check your input of lon/lat should be in equal length"}))

    check_lonlat(loni, lati)

    onlyOnePt = False
    if len(loni) == 1:
        onlyOnePt = True

    if append is None:
        append = 'z'

    variables = list(set([var.strip() for var in append.split(
        ',') if var.strip() in ['z', 'u', 'v']]))
    if not variables:
        raise HTTPException(
            status_code=400, detail="Invalid variable(s). Allowed variables are 'z', 'u', 'v'")
    variables.sort()  # in-place sort not return anything

    if constituent is None:
        cons = config.cons
    else:
        cons = _ordered_valid_tokens(constituent, config.cons)
        if not cons:
            raise HTTPException(
                status_code=400, detail="Invalid constituents. Allowed constituents are 'q1','o1','p1','k1','n2','m2','s1','s2','k2','m4','ms4','mn4','2n2','mf','mm'")

    if complex is None:
        complex = 'amp,ph'

    pars = []
    if ',' in complex:
        pars = _ordered_valid_tokens(complex, ['amp', 'ph', 'hc'])
    elif complex.strip() in ['amp', 'ph', 'hc']:
        pars=[complex.strip()]

    if not pars:
        pars = ['amp', 'ph']

    mode = 'list' if mode is None else mode.lower()

    if onlyOnePt:
        mode = mode + ',onlyOnePt'

    tol, default_tol = resolve_tolerance(tol)

    # v0.3.0 Stage 3: vectorized point-paired (NOT Cartesian) nearest
    # selection via the adapter — the /api/tide/const access pattern. Used
    # for both single- and multi-point requests (this is NOT a bbox/map
    # query and is never routed through plan_bbox).
    try:
        dsub = config.adapter.sel_points(
            loni, lati, tol, constituents=cons, default_tol=default_tol)
    except KeyError as exc:
        raise HTTPException(
            status_code=400,
            detail="One or more requested points are outside the tide grid "
                   "coverage (beyond the selection tolerance).") from exc

    out = get_constituent_vec(config.adapter, dsub, loni, lati,
                              vars=pars, constituent=cons, type=variables)

    if mode is not None and 'object' in mode:
        # Serialize the data to JSON
        # json_data = json.dumps(out_encoded)
        return ORJSONResponse(content=jsonable_encoder(custom_encoder(out)))

    dfout = const_to_output_vec(out, mode)
    #dfout = dfout.where(pd.notna(dfout), None)
    #print(dfout)
    if mode is not None and 'row' in mode:
        df1 = pl.from_pandas(dfout)
        return ORJSONResponse(content=df1.to_dicts())

    return ORJSONResponse(content=dfout.to_dict())
