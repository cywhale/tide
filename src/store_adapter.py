"""v0.3.0 Stage 3 store adapter (spec D9).

Schema-keyed, fail-closed adapter presenting ONE uniform interface over
both store schemas so the runtime never branches on schema and a rollback
is a single `TIDE_ZARR_PATH` env change + restart:

  * legacy tpxo9   — `z_amp/z_ph/u_amp/u_ph/v_amp/v_ph` on `lon/lat`;
                     hc = amp * exp(-i*ph*pi/180)
  * tpxo10-cgrid-v1 — `z_Re/z_Im` + D12-centered `uz_*/vz_*` on the z-grid
                     (`lon_z/lat_z`); hc = scale * (Re + 1j*Im), masked
                     where the per-node flag == 2 (invalid)

Uniform interface (schema mapping ONLY — no resampling, no native-node
access, no runtime regridding; D12): coordinate names; scalar-point,
vectorized multipoint, and dateline-aware bbox selection; and
per-variable complex harmonic constants preserving the legacy units
(z in metres, u/v in cm/s), array shape, and phase convention, so the
downstream pyTMD prediction interface is unchanged. (TPXO10 values
differ from TPXO9 — different model generation; true rollback byte
parity is for the legacy store, proven by the G3 golden test.)

Binding contracts:
  * RAW READ (G2 raw-read contract): stores are opened with
    `mask_and_scale=False` — the tpxo10 fill_values are STRUCTURAL
    (flags fill=2, Re/Im fill=0), not CF missing-value sentinels.
  * DIRECT (D5 open-mode): `chunks=None` (no dask). Callers may NOT
    override the binding open params (reserved-kwarg guard).
  * FAIL CLOSED (D9): full required-variable + required-coordinate +
    discriminating-dtype validation at startup; a missing
    `tide_store_schema` attr is accepted as legacy ONLY if the full
    legacy contract holds; anything else aborts.
  * LAZY: selection happens before materialization — selection on the
    lazy dataset, `.values` only on the selected subset.
  * CIRCULAR LONGITUDE (v0.3.5): every selection takes longitudes in
    [-180, 180] or [0, 360] and treats the store longitudes as a ring, so
    the first and last nodes are neighbours. Nothing is assumed about where
    the ring starts; a regional store still rejects points it does not cover.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import numpy.ma as ma
import xarray as xr

SCHEMA_TPXO10 = "tpxo10-cgrid-v1"
_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZARR_RELPATH = "data/tpxo10.zarr"

# unit conventions feeding the legacy pyTMD path (preserved exactly):
#   z  -> metres ;  u/v -> cm/s
Z_SCALE = 1e-3        # tpxo10 z_Re/z_Im (mm) -> m
UV_SCALE = 100.0      # tpxo10 uz/vz (m/s)    -> cm/s
FLAG_INVALID = 2

# Accepted input domain: [-180, 180] and [0, 360] longitudes.
LON_MIN, LON_MAX = -180.0, 360.0
LAT_MIN, LAT_MAX = -90.0, 90.0
COORDINATE_ERROR = ("Invalid coordinates: longitude must be within [-180, 360] "
                    "and latitude within [-90, 90] degrees.")

# binding open params the caller may NEVER override (F2 / G2 raw-read + D5)
_RESERVED_OPEN_KWARGS = {"mask_and_scale", "chunks", "decode_times"}
_ALLOWED_OPEN_KWARGS = {"consolidated", "storage_options"}

# Structural contracts validated fail-closed at startup (round 20): each
# entry is var -> (expected dims tuple, expected dtype). dtype is an exact
# numpy type for tpxo10 (locks int32/float32/uint8) or a kind string for
# legacy float amp/ph (robust to float32/64). Dim TUPLES lock axis order
# so a transposed store (e.g. (constituents, lat, lon)) is rejected.
_LAT, _LON, _CON = "lat_z", "lon_z", "constituents"
TPXO10_VAR_SPEC = {
    "z_Re": ((_LAT, _LON, _CON), np.int32),
    "z_Im": ((_LAT, _LON, _CON), np.int32),
    "uz_Re": ((_LAT, _LON, _CON), np.float32),
    "uz_Im": ((_LAT, _LON, _CON), np.float32),
    "vz_Re": ((_LAT, _LON, _CON), np.float32),
    "vz_Im": ((_LAT, _LON, _CON), np.float32),
    "z_flag": ((_LAT, _LON), np.uint8),
    "uz_flag": ((_LAT, _LON), np.uint8),
    "vz_flag": ((_LAT, _LON), np.uint8),
}
TPXO10_REQUIRED_COORDS = (_LON, _LAT, _CON)
TPXO10_MONOTONE_COORDS = (_LON, _LAT)
LEGACY_VAR_SPEC = {
    f"{v}_{p}": (("lat", "lon", "constituents"), "f")
    for v in "zuv" for p in ("amp", "ph")
}
LEGACY_REQUIRED_COORDS = ("lon", "lat", "constituents")
LEGACY_MONOTONE_COORDS = ("lon", "lat")
# kept for back-compat references
LEGACY_REQUIRED_VARS = list(LEGACY_VAR_SPEC)
TPXO10_REQUIRED_VARS = list(TPXO10_VAR_SPEC)


def valid_lonlat(lon, lat) -> bool:
    """True if every longitude is in [-180, 360] and every latitude in
    [-90, 90] degrees. NaN and infinities are not."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    return bool(np.all((lon >= LON_MIN) & (lon <= LON_MAX))
                and np.all((lat >= LAT_MIN) & (lat <= LAT_MAX)))


def bbox_arc(lon0: float, lon1: float) -> tuple[float, float]:
    """The longitudes a bbox request means, as (west, east): eastward from
    `west`, `east - west` degrees wide (0 to 360). `east` may exceed 360 when
    the arc crosses the seam. The only place that decides the direction.

    In order, `lon0 < lon1` is taken as it is, however wide. Reversed, the
    ends are sorted if they are at most 180 degrees apart, and otherwise the
    arc runs eastward from `lon0` across 0 or 180; a reversed pair never means
    more than 180 degrees. Takes values accepted by `valid_lonlat`; raises
    ValueError for mixed conventions and for a reversed full circle."""
    if min(lon0, lon1) < 0 and max(lon0, lon1) > 180:
        raise ValueError("lon0 and lon1 must use the same longitude convention: both in "
                         "[-180, 180] or both in [0, 360].")
    if (lon0, lon1) in ((360, 0), (180, -180)):
        raise ValueError("For the full circle use lon0=0&lon1=360 or lon0=-180&lon1=180.")
    if lon0 <= lon1:
        return lon0, lon1
    if lon0 - lon1 <= 180 + 1e-9:       # 256.1 - 76.1 is 180.00000000000003
        return lon1, lon0
    return lon0, lon1 + 360


class StoreSchemaError(RuntimeError):
    """Fail-closed schema detection error (D9)."""


def get_zarr_path(default: Optional[str] = None) -> str:
    """Single source of the runtime store path (spec Stage 3 store-path
    audit). `TIDE_ZARR_PATH` is used verbatim if set (absolute or
    caller-relative); otherwise the default resolves against the REPO
    ROOT, not the process cwd (F8)."""
    env = os.environ.get("TIDE_ZARR_PATH")
    if env:
        return env
    if default is not None:
        return default
    return str(_REPO_ROOT / DEFAULT_ZARR_RELPATH)


def open_store(path: Optional[str] = None, **open_kwargs) -> "StoreAdapter":
    """Open the store RAW + DIRECT and return a fail-closed adapter.
    Reserved binding params cannot be overridden (F2)."""
    bad = _RESERVED_OPEN_KWARGS & set(open_kwargs)
    if bad:
        raise ValueError(
            f"open_store: binding params {sorted(bad)} are fixed by contract "
            "(mask_and_scale=False, chunks=None) and cannot be overridden")
    extra = set(open_kwargs) - _ALLOWED_OPEN_KWARGS
    if extra:
        raise ValueError(f"open_store: unsupported kwargs {sorted(extra)}")
    path = path or get_zarr_path()
    ds = xr.open_zarr(path, decode_times=False, mask_and_scale=False,
                      chunks=None, **open_kwargs)
    return make_adapter(ds)


def _check_dtype(name, actual, expected, label):
    if isinstance(expected, str):  # kind check (legacy floats)
        if actual.kind != expected:
            raise StoreSchemaError(
                f"{label}: {name} dtype kind {actual.kind!r} != {expected!r} "
                "(store likely CF-decoded — open raw with mask_and_scale=False)")
    elif actual != np.dtype(expected):  # exact (tpxo10 int32/float32/uint8)
        raise StoreSchemaError(
            f"{label}: {name} dtype {actual} != expected {np.dtype(expected)} "
            "(store likely CF-decoded — open raw with mask_and_scale=False)")


def _validate(ds: xr.Dataset, var_spec, coords_, monotone, label: str) -> None:
    # variables: presence + exact dim-tuple (axis order) + dtype
    for name, (dims, dtype) in var_spec.items():
        if name not in ds.variables:
            raise StoreSchemaError(f"{label}: missing variable {name}")
        if tuple(ds[name].dims) != dims:
            raise StoreSchemaError(
                f"{label}: {name} dims {tuple(ds[name].dims)} != {dims} "
                "(axis order / transposition mismatch)")
        _check_dtype(name, ds[name].dtype, dtype, label)
    # coordinates: presence + DIMENSION coordinate (self-indexing 1-D, so
    # xarray can build an index for nearest selection — round 21). A 1-D
    # coord on a foreign dim (e.g. lon_z indexed by 'x') would pass a bare
    # ndim check yet KeyError at sel() time.
    for c in coords_:
        if c not in ds.coords and c not in ds.variables:
            raise StoreSchemaError(f"{label}: missing coordinate {c}")
        if tuple(ds[c].dims) != (c,):
            raise StoreSchemaError(
                f"{label}: coordinate {c} is not a dimension coordinate "
                f"(dims={tuple(ds[c].dims)}, expected ({c!r},))")
    # numeric coords strictly increasing + finite
    for c in monotone:
        vals = np.asarray(ds[c].values)
        if not np.all(np.isfinite(vals)):
            raise StoreSchemaError(f"{label}: coordinate {c} has non-finite values")
        if not np.all(np.diff(vals) > 0):
            raise StoreSchemaError(
                f"{label}: coordinate {c} is not strictly increasing")
    # constituents: non-empty and unique (must build a unique label index)
    cons = np.asarray(ds["constituents"].values)
    if cons.size == 0:
        raise StoreSchemaError(f"{label}: constituents coordinate is empty")
    if len(set(cons.tolist())) != cons.size:
        raise StoreSchemaError(f"{label}: constituents contains duplicates")


def make_adapter(ds: xr.Dataset) -> "StoreAdapter":
    schema = ds.attrs.get("tide_store_schema")
    if schema == SCHEMA_TPXO10:
        _validate(ds, TPXO10_VAR_SPEC, TPXO10_REQUIRED_COORDS,
                  TPXO10_MONOTONE_COORDS, f"schema {schema!r}")
        return Tpxo10Adapter(ds)
    if schema is None:
        _validate(ds, LEGACY_VAR_SPEC, LEGACY_REQUIRED_COORDS,
                  LEGACY_MONOTONE_COORDS,
                  "no tide_store_schema attr -> legacy candidate")
        return LegacyAdapter(ds)
    raise StoreSchemaError(f"unknown tide_store_schema {schema!r}")


def _amp_ph_from_hc(hc: np.ndarray):
    """Polar form (amp, phase[deg]) carrying hc's mask EXPLICITLY, so an
    invalid (flag==2) cell stays masked through `np.angle` (which does not
    reliably preserve the mask) — callers fill it to NaN at the
    serialization/prediction boundary, never to 0 (round 23 F1)."""
    mask = ma.getmaskarray(hc) if ma.isMaskedArray(hc) else None
    data = ma.getdata(hc)
    amp = np.abs(data)
    ph = np.rad2deg(-np.angle(data)) % 360.0
    if mask is not None:
        amp = ma.array(amp, mask=mask)
        ph = ma.array(ph, mask=mask)
    return amp, ph


class StoreAdapter:
    """Uniform interface base. Subclasses set coord names and implement
    `_hc_from_subset`. All selection methods operate on the lazy dataset
    and materialize only the selected subset."""

    schema: str = ""
    lon_name: str = "lon"
    lat_name: str = "lat"

    def __init__(self, ds: xr.Dataset):
        self.ds = ds
        self.constituents = [str(c) for c in ds["constituents"].values]
        # Longitude ring: the distinct meridians, eastward from the first
        # node (a last node 360 degrees east of the first repeats it).
        lon = np.asarray(self.lon, dtype=float)
        self._ring = lon[lon < lon[0] + 360.0 - 1e-6]
        self._seam_gap = self._ring[0] + 360.0 - self._ring[-1]

    @property
    def lon(self) -> np.ndarray:
        return self.ds[self.lon_name].values

    @property
    def lat(self) -> np.ndarray:
        return self.ds[self.lat_name].values

    def select_constituents(self, ds: xr.Dataset, constituents) -> xr.Dataset:
        if constituents is None:
            return ds
        return ds.sel(constituents=list(constituents))

    # -- selection (lazy; no data .values here) ----------------------------
    def _half_cell(self, tol: float) -> float:
        """A default `tol` of half a nominal cell, widened to half the seam
        cell. The 0/360 cell of the TPXO grids is 4e-6 degree wider than the
        rest, so half a nominal cell would leave a gap at its middle. A seam
        more than 1% wider is a coverage limit instead, and a `tol` that does
        not cover the other cells is returned as it is."""
        step = np.diff(self._ring).max(initial=0.0)
        if self._seam_gap <= 1.01 * step and tol >= step / 2 - 1e-9:
            return max(tol, self._seam_gap / 2)
        return tol

    def nearest_lon(self, lons, tol: float, default_tol: bool = False) -> np.ndarray:
        """Index of the store longitude nearest to each of `lons` (degrees,
        [-180, 360]) by circular distance, or -1 beyond `tol`. A tie goes
        east, as in pandas. O(n log N), without a distance matrix.

        `default_tol=True` says that `tol` is the default half cell, not a
        limit the user gave: only then is the whole seam cell covered."""
        ring = self._ring
        lons = np.asarray(lons, dtype=float)
        x = np.mod(lons, 360.0)
        x = np.where(x < ring[0], x + 360.0, x)
        x = np.where(x >= ring[0] + 360.0, x - 360.0, x)
        west = np.clip(np.searchsorted(ring, x, side="right") - 1, 0, None)
        east = (west + 1) % len(ring)
        d_west = x - ring[west]
        d_east = ring[east] + np.where(east == 0, 360.0, 0.0) - x
        ok = (np.minimum(d_west, d_east) <= (self._half_cell(tol) if default_tol else tol)) \
            & (lons >= LON_MIN) & (lons <= LON_MAX)
        return np.where(ok, np.where(d_west < d_east, west, east), -1)

    def nearest_lat(self, lats, tol: float) -> np.ndarray:
        """Index of the store latitude nearest to each of `lats`, or -1
        beyond `tol`. Latitude does not wrap."""
        return self.ds.indexes[self.lat_name].get_indexer(
            np.asarray(lats, dtype=float),
            method="nearest", tolerance=tol)

    def _nearest_nodes(self, lons, lats, tol: float, default_tol: bool):
        lon_idx = self.nearest_lon(lons, tol, default_tol)
        lat_idx = self.nearest_lat(lats, tol)
        if np.any(lon_idx < 0) or np.any(lat_idx < 0):
            raise KeyError("not all points are within tolerance of the grid")
        return lon_idx, lat_idx

    def sel_point(self, lon: float, lat: float, tol: float,
                  constituents: Optional[Iterable] = None,
                  default_tol: bool = False) -> xr.Dataset:
        """Nearest node to one point; KeyError beyond `tol` (see
        `nearest_lon` for `default_tol`)."""
        lon_idx, lat_idx = self._nearest_nodes([lon], [lat], tol, default_tol)
        ds = self.select_constituents(self.ds, constituents)
        return ds.isel({self.lon_name: int(lon_idx[0]), self.lat_name: int(lat_idx[0])})

    def sel_points(self, lons: Sequence[float], lats: Sequence[float],
                   tol: float, constituents: Optional[Iterable] = None,
                   default_tol: bool = False) -> xr.Dataset:
        """Vectorized point-paired (NOT Cartesian) nearest selection over a
        `points` dimension — the /api/tide/const access pattern (F3).
        Preserves point order; duplicate coordinates yield duplicate rows;
        any point beyond `tol` raises KeyError (see `nearest_lon` for
        `default_tol`)."""
        lon_idx, lat_idx = self._nearest_nodes(lons, lats, tol, default_tol)
        ds = self.select_constituents(self.ds, constituents)
        return ds.isel({self.lon_name: xr.DataArray(lon_idx, dims="points"),
                        self.lat_name: xr.DataArray(lat_idx, dims="points")})

    def _unrolled(self, x: float, side: str) -> int:
        """searchsorted on the ring repeated every 360 degrees: node i of
        turn k has position i + k * len(ring)."""
        turn = math.floor((x - self._ring[0]) / 360.0)
        i = np.searchsorted(self._ring, x - 360.0 * turn, side=side)
        return int(i) + turn * len(self._ring)

    def _end_halo(self, x: float, halo: float) -> float:
        in_seam_cell = (x - self._ring[0]) % 360.0 > self._ring[-1] - self._ring[0]
        return self._half_cell(halo) if in_seam_cell else halo

    def bbox_indices(self, lon0: float, lon1: float, lat0: float, lat1: float,
                     sample: int = 1, halo: float = 0.0):
        """Resolve the post-halo, post-`sample` INTEGER index arrays
        (lat_idx, lon_idx) for a bbox from the COORDINATE arrays only — no
        data is touched, so the planner can count + cap before any
        selection. Bounds are inclusive.

        The longitudes are the arc from `lon0` EASTWARD to `lon1`, `lon1 -
        lon0` degrees wide as given (so -180..180 is the full circle), or 360
        more when `lon0 > lon1`. Indices follow the arc from west to east
        across the 0/360 seam, each node at most once, and the stride is
        applied after that (round 22 F1/F5).

        A halo of half a cell reaches the node nearest to either end. In the
        slightly wider seam cell that takes `_half_cell(halo)`, for an end
        that lies in it and for no other."""
        lat = self.lat
        jlo = int(np.searchsorted(lat, lat0 - halo, side="left"))
        jhi = int(np.searchsorted(lat, lat1 + halo, side="right"))
        lat_idx = np.arange(jlo, jhi)[::sample]

        n = len(self._ring)
        width = lon1 - lon0 if lon0 <= lon1 else lon1 - lon0 + 360.0
        west, east = lon0 % 360.0, lon1 % 360.0
        turns = round((west + width - east) / 360.0)
        ilo = self._unrolled(west - self._end_halo(west, halo), "left")
        ihi = self._unrolled(east + self._end_halo(east, halo), "right") + turns * n
        lon_full = np.arange(ilo, min(ihi, ilo + n)) % n
        return lat_idx, lon_full[::sample]

    def isel_grid(self, lat_idx, lon_idx,
                  constituents: Optional[Iterable] = None) -> xr.Dataset:
        """Orthogonal (outer) integer selection on the z-grid producing a
        (len(lat_idx), len(lon_idx)) map. Lazy until materialized; reads
        only the chunks covering the indices (incl. the wrap pieces)."""
        ds = self.select_constituents(self.ds, constituents)
        return ds.isel({self.lat_name: np.asarray(lat_idx),
                        self.lon_name: np.asarray(lon_idx)})

    def sel_bbox(self, lon0: float, lon1: float, lat0: float, lat1: float,
                 constituents: Optional[Iterable] = None, halo: float = 0.0
                 ) -> xr.Dataset:
        """Seam-aware bbox selection (sample=1) via index isel — lazy, no
        eager concat (round 22). See `bbox_indices` for the bounds."""
        lat_idx, lon_idx = self.bbox_indices(lon0, lon1, lat0, lat1,
                                             sample=1, halo=halo)
        return self.isel_grid(lat_idx, lon_idx, constituents)

    def subsample(self, sub: xr.Dataset, step: int) -> xr.Dataset:
        return sub.isel({self.lon_name: slice(None, None, step),
                         self.lat_name: slice(None, None, step)})

    def coord_values(self, sub: xr.Dataset):
        return sub[self.lon_name].values, sub[self.lat_name].values

    def grid_shape(self, sub: xr.Dataset):
        return sub.sizes[self.lat_name], sub.sizes[self.lon_name]

    # -- uniform harmonic-constant accessors -------------------------------
    def _hc_from_subset(self, sub: xr.Dataset, var: str) -> np.ndarray:
        raise NotImplementedError

    def hc(self, sub: xr.Dataset, var: str) -> np.ndarray:
        """Complex harmonic constants for `var` ('z'|'u'|'v') over the
        already-selected subset, in legacy native units (z: m, u/v: cm/s).
        Returns a numpy (possibly masked) array; the constituent axis is
        last, spatial/point dims precede it as in the subset."""
        return self._hc_from_subset(sub, var)

    def amp_ph(self, sub: xr.Dataset, var: str):
        """(amplitude, phase[deg]) in the legacy convention, derived from
        hc — the form the /api/tide/const endpoint returns."""
        return _amp_ph_from_hc(self.hc(sub, var))


class LegacyAdapter(StoreAdapter):
    schema = "legacy-tpxo9"
    lon_name = "lon"
    lat_name = "lat"

    def _hc_from_subset(self, sub: xr.Dataset, var: str) -> np.ndarray:
        amp = np.asarray(sub[f"{var}_amp"].values)
        ph = np.asarray(sub[f"{var}_ph"].values)
        hc = amp * np.exp(-1j * ph * np.pi / 180.0)
        return ma.array(hc, mask=np.isnan(hc))


class Tpxo10Adapter(StoreAdapter):
    schema = SCHEMA_TPXO10
    lon_name = "lon_z"
    lat_name = "lat_z"

    # runtime reads ONLY z-grid vars (D12): z_Re/z_Im and the centered
    # uz/vz; native u/v nodes and hz/hu/hv are never touched here.
    _VARMAP = {
        "z": ("z_Re", "z_Im", "z_flag", Z_SCALE),
        "u": ("uz_Re", "uz_Im", "uz_flag", UV_SCALE),
        "v": ("vz_Re", "vz_Im", "vz_flag", UV_SCALE),
    }

    def _hc_from_subset(self, sub: xr.Dataset, var: str) -> np.ndarray:
        re_v, im_v, flag_v, scale = self._VARMAP[var]
        re = np.asarray(sub[re_v].values).astype(np.float64)
        im = np.asarray(sub[im_v].values).astype(np.float64)
        hc = scale * (re + 1j * im)
        flag = np.asarray(sub[flag_v].values)  # 2D / 1D-points (no cons axis)
        mask = np.isnan(hc)
        if hc.ndim == flag.ndim + 1:
            mask = mask | (flag == FLAG_INVALID)[..., np.newaxis]
        else:
            mask = mask | (flag == FLAG_INVALID)
        return ma.array(hc, mask=mask)
