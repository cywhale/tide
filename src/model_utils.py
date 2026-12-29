import re
from datetime import datetime, timedelta, timezone

import numpy as np
import numpy.ma as ma
import pandas as pd
from dateutil.parser import parse as parse_date
from scipy.interpolate import RectBivariateSpline
from pyTMD.io import model, GOT, ATLAS
from pyTMD import predict
from timescale.time import convert_calendar_dates
# from pyTMD.time import convert_calendar_dates after pyTMD 2.1.2
# from pyTMD.load_constituent import load_constituent #deprecated after pyTMD 2.1.2
import pyTMD.arguments


# Create model object
def get_tide_model(model_name, model_directory, model_format, compressed=False):
    return model(model_directory, format=model_format, compressed=compressed).elevation(model_name)


# Create current model object
def get_current_model(model_name, model_directory, model_format, compressed=False):
    return model(model_directory, format=model_format, compressed=compressed).current(model_name)


# Load and interpolate tidal constants
def get_tide_constants(lon, lat, tide_model, model_name, isCurrModel=False):
    if 'GOT' in model_name:
        constituents = GOT.read_constants(
            tide_model.model_file, compressed=tide_model.compressed)
        amp, ph = GOT.interpolate_constants(np.array([lon]), np.array([lat]),
                                            constituents, scale=tide_model.scale,
                                            method='spline', extrapolate=True)

    elif 'atlas' in model_name:
        scale = 1e-4 if isCurrModel else tide_model.scale
        constituents = ATLAS.read_constants(
            tide_model.grid_file, tide_model.model_file, type=tide_model.type, compressed=tide_model.compressed)
        amp, ph, D = ATLAS.interpolate_constants(
            np.atleast_1d(lon), np.atleast_1d(lat),
            constituents, type=tide_model.type, scale=scale, #tide_model.scale, #use 1e-4 before pyTMD new release
            method='spline', extrapolate=True)

    return constituents, amp, ph


def get_tide_time(start_date, end_date):
    """Every hour from start_date to end_date, as days since 1992-01-01 UTC for
    the prediction, and as given for the labels. Aware times are converted to
    UTC; naive times are UTC. Microseconds count."""
    hour = timedelta(hours=1)
    count = (end_date - start_date) // hour + 1 if start_date <= end_date else 0
    dtime = [start_date + k * hour for k in range(count)]
    tide_time = []
    for moment in dtime:
        if moment.tzinfo is not None:
            moment = moment.astimezone(timezone.utc)
        tide_time.append(convert_calendar_dates(
            moment.year, moment.month, moment.day, moment.hour, moment.minute,
            moment.second + moment.microsecond / 1e6))
    return np.array(tide_time), dtime


# ---------- times in a query ----------

_HOUR = r"(?:[01]\d|2[0-3])"
_MINUTE = r"[0-5]\d"
_DATE = r"\d{4}-\d{2}-\d{2}"
_SECONDS = r"(?::\d{2}(?:\.\d{1,9})?)?"
# The only form known to name a fixed moment; its offset is a subset of _OFFSET.
_FIXED = re.compile(
    rf"{_DATE}(?:[T ]\d{{2}}(?::\d{{2}}{_SECONDS})?(?:Z|[+-]{_HOUR}(?::?{_MINUTE})?)?)?", re.ASCII)
# "+08:00" sent without %2B arrives as " 08:00".
_LOST_PLUS = re.compile(rf"({_DATE}[T ]\d{{2}}:\d{{2}}{_SECONDS}) ({_HOUR}:{_MINUTE})", re.ASCII)
_OFFSET = re.compile(rf"([+-])({_HOUR}|\d)(?::?({_MINUTE}))?", re.ASCII)
_AFTER_CLOCK = re.compile(      # what may be an offset: a sign and digits after a time of day
    r"(?:\d:\d{2}(?::\d{2})?|T\d{1,2}(?:\d{2}){0,2}|(?:^|\s)\d{1,2})(?:[.,]\d+)?"
    r"\s?(?:[ap]m?)?\s?([+-][\d:]+)(?!\S)", re.ASCII | re.IGNORECASE)
_STRAY_OFFSET = re.compile(     # an offset at the start, after a space, or between the date and the time
    r"(?:^|\s)[+-]\d|(?:\d{4}[+-](?:\d{2}:?\d{2}|\d:\d{2})"
    r"|(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{8})[+-]\d{1,2}(?::?\d{2})?)\s+\d", re.ASCII)
_TWO_TIMES = re.compile(rf"\d:\d{{2}}.*\s\d{{1,2}}:\d{{2}}|{_DATE}[T ]\d{{2}}\s+\d{{1,2}}:\d{{2}}", re.ASCII)
_UTC_AND_SIGN = re.compile(r"(?:utc|gmt|(?<![a-z])z)\s*[+-]", re.IGNORECASE)
_TIME_FIRST = re.compile(r"\d{1,2}:")
_UTC_NAMES = {"utc", "gmt", "z"}
_WORDS = _UTC_NAMES | set(
    "t am pm a p q h hour hours m minute minutes s second seconds at on and ad of st nd rd th "
    "mon monday tue tuesday wed wednesday thu thursday fri friday sat saturday sun sunday "
    "jan january feb february mar march apr april may jun june jul july aug august "
    "sep sept september oct october nov november dec december".split())


def parse_query_time(text: str, now: datetime) -> tuple[pd.Timestamp, bool]:
    """The time `text` names, and whether it is known to be a fixed moment:
    a reply to anything else must not be cached.

    now: the current time, naive UTC. A result without an offset is UTC.
    Raises ValueError or OverflowError for what is not a time, has an ambiguous
    or illegal offset, or does not fit in nanoseconds (1677 to 2262).
    """
    if text in ("now", "today"):
        return pd.Timestamp(now), False
    lost = _LOST_PLUS.fullmatch(text)
    if lost:
        text = "+".join(lost.groups())
    if _FIXED.fullmatch(text):
        return pd.to_datetime(text), True

    words = {word.lower() for word in re.findall(r"[^\W\d_]+", text)}
    if not words <= _WORDS:
        raise ValueError("unknown word or time zone name")
    if _TWO_TIMES.search(text):
        raise ValueError("more than one time of day")
    if _UTC_AND_SIGN.search(text):
        raise ValueError("ambiguous offset")
    parsed = text
    if _TIME_FIRST.match(text):     # pandas would take a missing date from the host's clock
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        parsed = parse_date(text, default=midnight).isoformat()
    value = pd.to_datetime(parsed)
    if value is pd.NaT:
        raise ValueError("not a time")
    _check_offset(text, value.utcoffset(), bool(words & _UTC_NAMES))
    return value, False


def _check_offset(text, parsed, names_utc):
    """The parsed offset must be written in the text, and no other: parsers read
    +08:60 as +09:00, UTC+8 as -08:00, and +09:00+08:00 as +08:00."""
    written = {}        # offset: the text without it
    for found in _AFTER_CLOCK.finditer(text):
        match = _OFFSET.fullmatch(found[1])
        if not match:
            raise ValueError("illegal offset")
        sign, hours, minutes = match.groups()
        offset = timedelta(hours=int(hours), minutes=int(minutes or 0))
        written[-offset if sign == "-" else offset] = text[:found.start(1)] + text[found.end(1):]
    if parsed is None:
        legal = "+" not in text
    elif names_utc:
        legal = not written and parsed == timedelta(0)
    else:
        rest = written.get(parsed, "+0")
        legal = not _STRAY_OFFSET.search(rest) and pd.to_datetime(rest).tzinfo is None
    if not legal:
        raise ValueError("ambiguous offset")


def query_span(start: pd.Timestamp, end: pd.Timestamp, limit: timedelta) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The two times in order and at most `limit` apart, both written with the
    offset of the earlier one. Raises ValueError if that cannot express the
    later one (within a day of the end of the nanosecond range)."""
    if start.value > end.value:                 # UTC nanoseconds
        start, end = end, start
    span = min(end.value - start.value, limit // timedelta(microseconds=1) * 1000)
    return start, start + pd.Timedelta(span, "ns")


# calculate complex phase in radians for Euler's
def get_tide_series(amp, ph, c, tide_time, format="netcdf", unit="cm", drop_mask=False):
    try:
        cph = -1j * ph * np.pi / 180.0
        # calculate constituent oscillation
        hc = (amp * np.exp(cph))[np.newaxis, :]
        # Create a mask where values are NA # or 0 #modified v0.1.1 let it contribute 0, not NA
        mask = np.isnan(hc) # | (hc == 0)

        # Convert hc to a masked array
        hc = ma.array(hc, mask=mask)

        DELTAT = np.zeros_like(tide_time)

        # Predict tide
        tide = predict.time_series(
            tide_time, hc, c, deltat=DELTAT, corrections=format)
        minor = predict.infer_minor(
            tide_time, hc, c, deltat=DELTAT, corrections=format)
        tide.data[:] += minor.data[:]
        # convert to centimeters
        if unit=='cm':
            tide.data[:] *= 100.0

        if not drop_mask:
            return tide

        tide.data[tide.mask] = np.nan
        out = tide.data
        return out

    except AttributeError as e:
        # Catch specific error when tide or minor prediction fails
        raise ValueError(
            "Error in tide prediction. This may be due to ininappropriate parameters, e.g., insufficient constituents. "
            f"Details: {str(e)}"
        ) from e
    except Exception as e:
        # General error handling
        raise ValueError(
            "An unexpected error occurred during tide prediction. "
            f"Details: {str(e)}"
        ) from e

# modified from pyTMD.predict.time_series() to get each constituent, not summer up
def time_series_for_constituents(t, hc, constituents, deltat=0.0):
    nt = len(t)
    # load the nodal corrections
    # pu, pf, G = pyTMD.arguments(
    #     t + 48622.0, constituents, deltat=deltat, corrections='ATLAS') #changed after pyTMD 2.1.2
    # number of days between MJD and the tide epoch (1992-01-01T00:00:00)
    _mjd_tide = 48622.0
    pu, pf, G = pyTMD.arguments.arguments(t + _mjd_tide,
        constituents,
        deltat=deltat,
        corrections='ATLAS'
    )
    # allocate for output time series
    ht = np.ma.zeros((nt, len(constituents)))
    # for each constituent
    for k, c in enumerate(constituents):
        # if corrections in ('OTIS', 'ATLAS', 'TMD3', 'netcdf'):
        # load parameters for each constituent
        # amp, ph, omega, alpha, species = load_constituent(c) #before pyTMD 2.1.1
        amp, ph, omega, alpha, species = pyTMD.arguments._constituent_parameters(c)
        th = omega * t * 86400.0 + ph + pu[:, k]
        # elif corrections in ('GOT', 'FES'):
        #   th = G[:, k] * np.pi / 180.0 + pu[:, k]
        ht[:, k] = pf[:, k] * hc.real[0, k] * \
            np.cos(th) - pf[:, k] * hc.imag[0, k] * np.sin(th)

    return ht


# Note dz is the data from Zarr
def get_tide_map(adapter, dsub, tide_time, format='netcdf', type=['u', 'v'], drop_dim=False):
    # v0.3.0 Stage 3: variable access goes through the store adapter (D9)
    # so this works unchanged across schemas. `adapter.hc(dsub, TYPE)`
    # returns the masked complex harmonic constants in the legacy units
    # (z metres, u/v cm/s) the prediction core already expects.
    DELTAT = np.zeros_like(tide_time)
    c = np.asarray(dsub.coords['constituents'].values)
    ny, nx = adapter.grid_shape(dsub)
    timelen = len(tide_time)
    tide = {}

    for TYPE in type:
        hc2d = adapter.hc(dsub, TYPE)            # (ny, nx, nc) masked
        shpx = hc2d.shape
        hc = hc2d.reshape((shpx[0] * shpx[1], shpx[2]))
        if not ma.isMaskedArray(hc):
            hc = ma.array(hc, mask=np.isnan(hc))

        if drop_dim:
            TIDE = predict.map(tide_time[0], hc, c,
                               deltat=DELTAT[0], corrections=format)
            MINOR = predict.infer_minor(
                tide_time[0], hc, c, deltat=DELTAT[0], corrections=format)
            tx = TIDE+MINOR
            tx.data[tx.mask] = np.nan
            tide[TYPE] = tx.data
        else:
            tide[TYPE] = np.ma.zeros((ny, nx, timelen))
            for hour in range(timelen):
                # print('Get tidal current in time: ', hour)
                # predict tidal elevations at time and infer minor corrections
                TIDE = predict.map(tide_time[hour], hc, c,
                                   deltat=DELTAT[hour], corrections=format)
                MINOR = predict.infer_minor(
                    tide_time[hour], hc, c, deltat=DELTAT[hour], corrections=format)
                # add major and minor components and reform grid
                # Reshape TIDE and MINOR to have the shape (ny, nx)
                # print("Before reshape, TIDE'shape")
                # print(TIDE.shape, MINOR.shape) #It's 1D ny*nx length!!
                tide[TYPE][:, :, hour] = np.reshape((TIDE+MINOR), (ny, nx))

    return tide


def get_current_map(*args, **kwargs):
    # LEGACY / RETIRED (v0.3.0 Stage 3): the original quiver-map helper
    # predates the adapter-based get_tide_map signature and the C-grid
    # schema. It is not used by the runtime; fail loudly rather than
    # surface a confusing signature error if some external caller revives
    # it. Reinstate against the adapter + query planner if ever needed.
    raise NotImplementedError(
        "get_current_map was retired in v0.3.0; rewrite it against the "
        "store adapter (D9) + query planner before use. See "
        "dev/legacy_tpxo9/ for the pre-migration TPXO9 tooling.")


# Ref/modified from pyTMD.interpolate.spline()
def spline_2d(
    lon_axis: np.ndarray,
    lat_axis: np.ndarray,
    data: np.ndarray,
    ilon: np.ndarray,
    ilat: np.ndarray,
    fill_value: float = None,
    dtype: str | np.dtype = np.float64,
    reducer=np.ceil,
    **kwargs
):
    # set default keyword arguments
    kwargs.setdefault('kx', 1)
    kwargs.setdefault('ky', 1)
    # verify that input data is masked array
    if not isinstance(data, np.ma.MaskedArray):
        data = np.ma.array(data)
        data.mask = np.zeros_like(data, dtype=bool)
    # interpolate gridded data values to data
    # npts = len(ilon)
    # allocate to output interpolated data array
    # out = np.ma.zeros((npts), dtype=dtype, fill_value=fill_value)
    # out.mask = np.ones((npts), dtype=bool)

    # interpolate gridded data values to data
    nlat, nlon = ilon.shape
    # allocate to output interpolated data array
    out = np.ma.zeros((nlat, nlon), dtype=dtype, fill_value=fill_value)
    out.mask = np.ones((nlat, nlon), dtype=bool)

    if np.iscomplexobj(data):
        s1 = RectBivariateSpline(
            lon_axis, lat_axis, data.data.real.T, **kwargs)
        s2 = RectBivariateSpline(
            lon_axis, lat_axis, data.data.imag.T, **kwargs)
        s3 = RectBivariateSpline(lon_axis, lat_axis, data.mask.T, **kwargs)
        # evaluate the spline at input coordinates #data.data may not be writeable
        # data.data.real[:] = s1.ev(lon, lat)
        # data.data.imag[:] = s2.ev(lon, lat)
        # data.mask[:] = reducer(s3.ev(lon, lat)).astype(bool)
        real_data = s1.ev(ilon, ilat).copy()
        imag_data = s2.ev(ilon, ilat).copy()
        out = np.ma.array(data=real_data + 1j * imag_data,
                          mask=reducer(s3.ev(ilon, ilat)).astype(bool))

    else:
        s1 = RectBivariateSpline(lon_axis, lat_axis, data.data.T, **kwargs)
        s2 = RectBivariateSpline(lon_axis, lat_axis, data.mask.T, **kwargs)
        # evaluate the spline at input coordinates
        out.data[:] = s1.ev(ilon, ilat).astype(dtype)
        out.mask[:] = reducer(s2.ev(ilon, ilat)).astype(bool)

    # return interpolated values
    return out
