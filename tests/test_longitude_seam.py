"""Circular longitude on the real TPXO axis (v0.3.5).

The synthetic store has the 10800 longitudes of both production stores: they
start at 0.033333 and end at 359.999996, so no node is at 0 or 360 and the
nearest one to 0 is the LAST. Its constants encode the node (`_node`), so each
test checks which cell was read, not only the status. Expected nodes come from
brute-force references here that share no code with the adapter.
"""
import json
import math
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

from src import query_planner as QP
from src import store_adapter as SA

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.5 / 30
LON = np.linspace(0.033333334014147384, 359.999995931178, 10800)
LAT = np.arange(-88.0, 89.0, 2.0)
CONS = ["m2", "k1"]
FIRST, LAST = 0, len(LON) - 1
INVALID = (int(np.argmin(np.abs(LAT - 40))), LAST)      # the node nearest to 0E, 40N

QUERIES = ["-180", "180", "-179.999", "-0.1", "-0.033333", "-0.017", "-0.016", "-0.01", "-0.001", "-0.0", "0",
           "0.001", "0.01", "0.016", "0.016664", "0.016666666666666666", "0.017", "0.033333", "179.999", "181",
           "270", "359.9", "359.99", "360"]
OUT_OF_RANGE = [("-180.001", "10"), ("360.001", "10"), ("500", "10"), ("1e300", "10"), ("0", "90.001"),
                ("0", "-90.001"), ("nan", "10"), ("0", "nan"), ("inf", "10"), ("-inf", "10"), ("0", "inf")]


def circular(a, b):
    return abs(math.remainder(float(a) - float(b), 360.0))


def nearest(axis, q):
    """Reference: index of the node nearest to `q` around the circle."""
    return min(range(len(axis)), key=lambda i: circular(axis[i], q))


def arc_nodes(axis, west, east, halo=TOL):
    """Reference: the nodes of the arc west..east, west first, each once: all
    within the halo, and the node nearest to either end."""
    unrolled = [(x + turn, i) for turn in (-360, 0, 360) for i, x in enumerate(axis)]
    found = {p for p in unrolled if west - halo <= p[0] <= east + halo}
    found |= {min(unrolled, key=lambda p: abs(p[0] - end)) for end in (west, east)}
    return list(dict.fromkeys(i for _, i in sorted(found)))


def _dataset(lon, lat):
    """z of node (j, i) is (1000 + i) + 1j*(j + 1) mm; u and v are the same."""
    shape = (len(lat), len(lon), len(CONS))
    dims = ("lat_z", "lon_z", "constituents")
    re = np.broadcast_to(1000 + np.arange(len(lon))[None, :, None], shape).astype(np.int32)
    im = np.broadcast_to(1 + np.arange(len(lat))[:, None, None], shape).astype(np.int32)
    flag = np.zeros(shape[:2], np.uint8)
    data = {"z_Re": (dims, re), "z_Im": (dims, im)}
    for v in ("uz", "vz"):
        data[f"{v}_Re"], data[f"{v}_Im"] = (dims, re.astype(np.float32)), (dims, im.astype(np.float32))
    for v in ("z_flag", "uz_flag", "vz_flag"):
        data[v] = (dims[:2], flag.copy())
    return xr.Dataset(data, coords={"lat_z": lat, "lon_z": lon, "constituents": np.array(CONS, "<U3")},
                      attrs={"tide_store_schema": SA.SCHEMA_TPXO10})


def _adapter(lon):
    return SA.make_adapter(_dataset(np.asarray(lon, float), np.array([0.0, 1 / 30, 2 / 30])))


def _node(real, imag):
    """(j, i) encoded in a z constant given in metres."""
    return round(imag * 1000) - 1, round(real * 1000) - 1000


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    import tide_app
    path = tmp_path_factory.mktemp("seam") / "tpxo10.zarr"
    ds = _dataset(LON, LAT)
    for v in ("z_flag", "uz_flag", "vz_flag"):
        ds[v].values[INVALID] = SA.FLAG_INVALID
    ds.to_zarr(path, mode="w", consolidated=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(path))
        with TestClient(tide_app.app, raise_server_exceptions=False) as c:
            yield c


@pytest.fixture
def usno(monkeypatch):
    """Replaces the USNO request; returns the parameters it was given."""
    import src.tide_forecast as tf
    sent = []

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"properties": {"data": {"sundata": [], "moondata": []}}}

    monkeypatch.setattr(tf, "_usno_cache", {})
    monkeypatch.setattr(tf.requests, "get", lambda url, params, timeout: sent.append(params) or Reply())
    return sent


@pytest.fixture
def predicted(monkeypatch):
    """Nodes whose constants reached the point prediction of either endpoint."""
    import src.tide_forecast as tf
    import tide_app
    nodes = []
    original = tide_app.get_tide_series

    def spy(amp, ph, *args, **kwargs):
        hc = amp[0] * np.exp(-1j * np.deg2rad(ph[0]))
        nodes.append(_node(hc.real, hc.imag))
        return original(amp, ph, *args, **kwargs)

    monkeypatch.setattr(tide_app, "get_tide_series", spy)
    monkeypatch.setattr(tf, "get_tide_series", spy)
    return nodes


@pytest.fixture
def no_selection(client, monkeypatch):
    """Answers 500 to a request that reaches the store."""
    import src.config as config

    def read(*args, **kwargs):
        raise AssertionError("the store was read")
    for name in ("sel_point", "sel_points", "isel_grid"):
        monkeypatch.setattr(config.adapter, name, read, raising=False)


def _const(client, lon, lat, **params):
    params = {"append": "z", "constituent": "m2", "complex": "hc", "mode": "object", **params}
    return client.get("/api/tide/const", params={
        **params, "lon": ",".join(map(str, lon)), "lat": ",".join(map(str, lat))})


def _nodes(body):
    return [None if re is None else _node(re, im) for re, im in zip(body["z_m2_real"], body["z_m2_imag"])]


# ---------- adapter: nearest longitude ----------

AXES = {
    "tpxo": LON,
    "from 0": np.arange(1080) / 3,
    "0 and 360": np.arange(1081) / 3,                   # both ends are the same meridian
    "from -180": -180 + np.arange(1080) / 3,
    "regional": 120 + np.arange(30) / 30,
    "regional from 0": np.arange(30) / 30,
}


@pytest.mark.parametrize("axis", AXES)
def test_nearest_lon_matches_brute_force(axis):
    lon = AXES[axis]
    adapter = _adapter(lon)
    step = lon[1] - lon[0]
    tol = 0.51 * step
    rng = np.random.default_rng(35)
    near_nodes = rng.choice(lon, 60) + rng.choice([-0.5, -0.49, 0, 0.49, 0.5], 60) * step
    q = np.concatenate([[float(x) for x in QUERIES], rng.uniform(-180, 360, 60), rng.uniform(-0.1, 0.1, 40),
                        (near_nodes + 180) % 360 - 180])
    got = adapter.nearest_lon(q, tol)
    assert got.shape == q.shape
    for x, i in zip(q, got):
        best = circular(lon[nearest(lon, x)], x)
        if best > tol:
            assert i == -1, x
        else:                                           # equal up to rounding at a midpoint
            assert i >= 0 and circular(lon[i], x) == pytest.approx(best, abs=1e-10), x


def test_the_repeated_meridian_is_one_node():
    adapter = _adapter(AXES["0 and 360"])
    assert adapter.nearest_lon([0.0, 360.0, -0.01], 0.1).tolist() == [0, 0, 0]
    assert adapter.bbox_indices(-1 / 3, 1 / 3, 0, 0)[1].tolist() == [1079, 0, 1]


def test_seam_midpoint_and_ties():
    adapter = _adapter(LON)
    middle = (LON[0] + LON[-1] - 360) / 2
    assert adapter.nearest_lon([middle - 1e-9, middle + 1e-9], TOL, default_tol=True).tolist() == [LAST, FIRST]
    # A tie goes east, inside the ring and at the seam, as pandas does.
    exact = _adapter(np.arange(360.0))
    assert exact.nearest_lon([10.5, 359.5, -0.5], 0.5).tolist() == [11, 0, 0]
    assert exact.ds.indexes["lon_z"].get_indexer([10.5], method="nearest").tolist() == [11]


def test_the_whole_circle_is_covered_by_the_default_tolerance():
    adapter = _adapter(LON)
    q = np.concatenate([np.linspace(-0.05, 0.05, 20001), (LON[:-1] + LON[1:]) / 2])
    assert adapter.nearest_lon(q, TOL, default_tol=True).min() >= 0


def test_a_given_tolerance_is_never_widened():
    adapter = _adapter(LON)
    x = 0.016664                                        # 0.0166681 from the last node, the nearest
    for tol in (0.016667, TOL, 0.0166680):
        assert adapter.nearest_lon([x], tol).tolist() == [-1]
        for select in (lambda: adapter.sel_point(x, 0, tol), lambda: adapter.sel_points([x], [0], tol)):
            with pytest.raises(KeyError):
                select()
    assert adapter.nearest_lon([x], 0.0166681).tolist() == [LAST]
    assert float(adapter.sel_point(x, 0, TOL, default_tol=True)["lon_z"]) == LON[-1]
    # The default covers a seam cell, not a gap, and only if it covers the other cells.
    assert adapter.nearest_lon([x], 0.01, default_tol=True).tolist() == [-1]
    regional = _adapter(np.arange(1, 10800) / 30)       # no node at 0: the seam is two cells wide
    assert regional.nearest_lon([0.0], TOL, default_tol=True).tolist() == [-1]


def test_a_smaller_tolerance_stays_strict_at_the_seam():
    adapter = _adapter(LON)
    d = circular(LON[-1], 0)                            # 4.07e-6
    assert adapter.nearest_lon([0.0], 1.01 * d).tolist() == [LAST]
    assert adapter.nearest_lon([0.0], 0.99 * d).tolist() == [-1]
    assert adapter.nearest_lon([0.01, 0.016664, 0.02], 0.009).tolist() == [-1, -1, -1]
    assert adapter.nearest_lon([LON[-1], LON[-1] - 360, LON[0]], 1e-12).tolist() == [LAST, LAST, FIRST]


def test_regional_stores_reject_uncovered_points():
    adapter = _adapter(AXES["regional"])
    west, east = 120.0, 120 + 29 / 30
    assert adapter.nearest_lon([west - 0.9 * TOL, west, east + 0.9 * TOL], TOL).tolist() == [0, 0, 29]
    assert set(adapter.nearest_lon([west - 0.02, east + 0.02, 0, 360, -120, 300], TOL)) == {-1}
    with pytest.raises(KeyError):
        adapter.sel_points([120.0, 0.0], [0.0, 0.0], TOL)
    with pytest.raises(KeyError):
        adapter.sel_point(0.0, 0.0, 0.25)


@pytest.mark.parametrize("bad", [-180.001, 360.001, 999.0, math.nan, math.inf, -math.inf])
def test_adapter_treats_other_longitudes_as_uncovered(bad):
    with np.errstate(invalid="ignore"), pytest.raises(KeyError):
        _adapter(LON).sel_point(bad, 0.0, 1.0)


def test_points_are_paired_and_read_only_their_chunks(tmp_path):
    class Counting(zarr.DirectoryStore):
        def __getitem__(self, key):
            keys.append(key)
            return super().__getitem__(key)

    keys = []
    ds = _dataset(LON[::100] - LON[0] + 0.1, np.arange(6.0))        # 108 nodes, 3.3 degrees apart
    ds.to_zarr(tmp_path / "s", mode="w", consolidated=True,
               encoding={v: {"chunks": (2, 4, 2)[:ds[v].ndim]} for v in ds.data_vars})
    adapter = SA.make_adapter(xr.open_zarr(Counting(str(tmp_path / "s")), decode_times=False,
                                           mask_and_scale=False, chunks=None, consolidated=True))
    keys.clear()
    sub = adapter.sel_points([-3.1, 0.1, -0.1], [5.0, 0.0, 5.0], 1.0)
    assert dict(sub.sizes) == {"points": 3, "constituents": 2}
    assert not [k for k in keys if k.startswith("z_")]
    hc = np.asarray(adapter.hc(sub, "z"))[:, 0]
    assert [_node(x.real, x.imag) for x in hc] == [(5, 107), (0, 0), (5, 0)]
    assert {k for k in keys if k.startswith("z_")} == {
        name + chunk for name, tail in (("z_Re/", ".0"), ("z_Im/", ".0"), ("z_flag/", ""))
        for chunk in ("2.26" + tail, "0.0" + tail, "2.0" + tail)}


# ---------- /api/tide/const ----------

def test_const_selects_the_nearest_node_and_keeps_the_input(client):
    lat = [10.0] * len(QUERIES)
    body = _const(client, QUERIES, lat).json()
    j = int(np.argmin(np.abs(LAT - 10)))
    expected = [nearest(LON, x) for x in QUERIES]
    assert _nodes(body) == [(j, i) for i in expected]
    assert body["grid_lon"] == pytest.approx([LON[i] for i in expected], abs=0)
    assert body["longitude"] == [float(x) for x in QUERIES] and body["latitude"] == lat
    for x, i in zip(QUERIES, expected):                 # alone: no other point can fail the request
        assert _nodes(_const(client, [x], [10]).json()) == [(j, i)]


@pytest.mark.parametrize("pair", [("0", "360"), ("-0.01", "359.99"), ("-90", "270"), ("-180", "180"), ("-179", "181")])
def test_both_conventions_give_the_same_model_values(client, pair):
    a, b = (_const(client, [x], [10], append="z,u,v", complex="amp,ph,hc").json() for x in pair)
    assert (a.pop("longitude"), b.pop("longitude")) == ([float(pair[0])], [float(pair[1])])
    assert a == b


@pytest.mark.parametrize("mode", ["list", "row", "long", "object"])
@pytest.mark.parametrize("source", ["lonlat", "jsonsrc"])
def test_every_format_for_both_sources(client, mode, source):
    lon, lat = [359.99, 0.0, 0.001, 120.0, 0.0], [10.0, 10.0, 12.0, -88.0, 10.0]
    params = {"append": "z,u", "constituent": "k1,m2", "complex": "amp,hc", "mode": mode}
    if source == "lonlat":
        body = _const(client, lon, lat, **params).json()
    else:
        body = client.get("/api/tide/const", params={
            **params, "jsonsrc": json.dumps({"longitude": lon, "latitude": lat})}).json()
    points = [(x, y, float(LON[nearest(LON, x)])) for x, y in zip(lon, lat)]
    if mode == "object":                                # columns in point order, duplicates kept
        assert list(zip(body["longitude"], body["latitude"], body["grid_lon"])) == points
        return
    if mode == "row":
        rows = body
    else:
        rows = [dict(zip(body, values)) for values in zip(*(c.values() for c in body.values()))]
    if mode == "long":                                  # 2 constituents x 2 types x 3 outputs per point
        assert [(r["longitude"], r["latitude"], r["grid_lon"]) for r in rows[::12]] == points
        assert len(rows) == 12 * len(points)
        return
    expected = {(*p, t) for p in points for t in "zu"}  # wide formats merge repeated points
    assert [(r["longitude"], r["latitude"], r["grid_lon"], r["type"]) for r in rows] == sorted(
        expected, key=lambda e: (e[0], e[1], e[2], e[3]))
    for r in rows:
        if r["type"] == "z":
            node = (int(np.argmin(np.abs(LAT - r["latitude"]))), nearest(LON, r["longitude"]))
            assert _node(r["m2_real"], r["m2_imag"]) == node
            assert r["m2_amp"] == pytest.approx(math.hypot(r["m2_real"], r["m2_imag"]))


def test_tolerance_and_nearest_mode_at_the_seam(client):
    j = int(np.argmin(np.abs(LAT - 10)))
    for params in ({"tol": 5e-6}, {"tol": 0.25}, {"tol": 0}, {"mode": "object,nearest"}):
        assert _nodes(_const(client, ["0", "360"], [10, 10], **params).json()) == [(j, LAST)] * 2
    for lon, tol in (("0", 1e-6), ("0.01", 0.005), ("359.99", 0.005), ("0", "nan")):
        r = _const(client, [lon], [10], tol=tol)
        assert r.status_code == 400 and "beyond the selection tolerance" in r.json()["detail"]
    assert _const(client, ["0"], [11]).status_code == 400       # latitude is not covered


@pytest.mark.parametrize("tol, status", [
    (None, 200), ("0", 200), ("-1", 200),               # the default half cell covers the seam cell
    ("0.016667", 400), (str(TOL), 400), ("0.016668", 400), ("0.0166681", 200), ("0.25", 200), ("9", 200),
    ("nan", 400)])
def test_a_given_tolerance_is_strict_on_every_endpoint(client, tol, status):
    """0.016664 is 0.0166681 from the nearest node."""
    extra = {} if tol is None else {"tol": tol}
    inline = json.dumps({"longitude": [0.016664, 120], "latitude": [10, 10]})
    for path, params in (("/api/tide", {"lon0": 0.016664, "lat0": 10}),
                         ("/api/tide/const", {"lon": "0.016664,120", "lat": "10,10"}),
                         ("/api/tide/const", {"jsonsrc": inline})):
        r = client.get(path, params={**params, **extra})
        assert r.status_code == status, (path, params)
        if status == 400:
            assert "outside the tide grid" in r.json()["detail"]


def test_a_given_tolerance_is_capped_at_a_quarter_degree(client):
    for lat, status in ((10.2, 200), (10.3, 400)):      # the rows are 2 degrees apart
        assert _const(client, [120], [lat], tol=9).status_code == status
        assert client.get("/api/tide", params={"lon0": 120, "lat0": lat, "tol": 9}).status_code == status


def test_global_two_degree_grid(client):
    lon = np.arange(-180, 180, 2)
    expected = [nearest(LON, x) for x in lon]
    for j, y in enumerate(LAT):
        r = _const(client, lon, [y] * len(lon))
        assert r.status_code == 200
        assert _nodes(r.json()) == [None if (j, i) == INVALID else (j, i) for i in expected]
    rows = _const(client, lon, [40.0] * len(lon), mode="row").json()
    assert sorted({*lon.tolist()} - {r["longitude"] for r in rows}) == [0]      # invalid cell: dropped, not zero


# ---------- /api/tide point and forecast ----------

@pytest.mark.parametrize("lon", QUERIES)
def test_point_and_forecast_predict_from_the_nearest_node(client, usno, predicted, lon):
    point = client.get("/api/tide", params={"lon0": lon, "lat0": 10, "start": "2023-07-25", "end": "2023-07-25T03"})
    forecast = client.get("/api/tide/forecast", params={"lon": lon, "lat": 10, "date": "2025-01-11", "tz": "+08:00"})
    assert point.status_code == forecast.status_code == 200
    i = nearest(LON, lon)
    assert predicted == [(int(np.argmin(np.abs(LAT - 10))), i)] * 2
    assert circular(point.json()["longitude"][0], LON[i]) < 1e-9 and len(point.json()["z"]) == 4

    body = forecast.json()
    assert (body["meta"]["lon"], body["meta"]["lat"], body["meta"]["timezone"]) == (float(lon), 10.0, "+08:00")
    assert body["days"][0]["local_date"] == "2025-01-11T00:00:00+08:00" and body["days"][0]["tide"]
    [sent] = usno
    lat_text, lon_text = sent["coords"].split(",")
    assert (sent["date"], sent["tz"], lat_text) == ("2025-01-11", "8", "10.0")
    assert -180 <= float(lon_text) <= 180 and circular(lon_text, lon) < 1e-8
    if float(lon) <= 180:
        assert float(lon_text) == float(lon)


def test_usno_coordinates_are_plain_decimals(client, usno):
    for lon in ("-0.01", "359.99", "0.00001", "359.99999", "-0.0", "360", "123.442"):
        client.get("/api/tide/forecast", params={"lon": lon, "lat": 10, "date": "2025-01-11"})
    # The cache (1e-4 degree) answers 359.99 from -0.01, and -0.0 and 360 from the points next to them.
    assert [p["coords"] for p in usno] == ["10.0,-0.01", "10.0,0.00001", "10.0,-0.00001", "10.0,123.442"]
    usno.clear()
    client.get("/api/tide/forecast", params={"lon": -0.0, "lat": -0.0, "date": "2025-01-12"})
    assert usno[0]["coords"] == "0.0,0.0"


# ---------- invalid coordinates ----------

@pytest.mark.parametrize("lon, lat", OUT_OF_RANGE)
def test_out_of_range_coordinates_are_rejected_everywhere(client, usno, no_selection, lon, lat):
    good = {"lon0": 1, "lat0": 1, "lon1": 2, "lat1": 2}
    requests = [("/api/tide", {"lon0": lon, "lat0": lat}), ("/api/tide", {**good, "lon0": lon, "lat0": lat}),
                ("/api/tide", {**good, "lon1": lon, "lat1": lat}),
                ("/api/tide/const", {"lon": f"1,{lon}", "lat": f"1,{lat}"}),
                ("/api/tide/forecast", {"lon": lon, "lat": lat, "date": "2025-01-11"})]
    if math.isfinite(float(lon)) and math.isfinite(float(lat)):
        requests.append(("/api/tide/const", {"jsonsrc": '{"longitude":[1,%s],"latitude":[1,%s]}' % (lon, lat)}))
    for path, params in requests:
        r = client.get(path, params=params)
        assert (r.status_code, r.json()) == (400, {"detail": SA.COORDINATE_ERROR}), (path, params)
    assert usno == []


# ---------- /api/tide bbox: which way round ----------

# lon0, lon1 -> west end and width, written out from the specification.
ARCS = [
    # either order, up to 180 degrees
    (120, 125, 120, 5), (125, 120, 120, 5), (-10, 10, -10, 20), (10, -10, -10, 20), (-0.1, 0.1, -0.1, 0.2),
    (0, 180, 0, 180), (180, 0, 0, 180), (256.1, 76.1, 76.1, 180), (90, -90, -90, 180), (360, 180, 180, 180),
    # reversed and further apart: eastward across 0 or 180
    (350, 10, 350, 20), (359.99, 0.01, 359.99, 0.02), (360, 10, 360, 10), (360, 0.01, 360, 0.01),
    (170, -170, 170, 20), (179, -179, 179, 2), (179.99, -179.99, 179.99, 0.02), (170, -180, 170, 10),
    (180, -179.99, 180, 0.01), (180.001, 0, 180.001, 179.999), (256.101, 76.1, 256.101, 179.999),
    (256.099, 76.1, 76.1, 179.999), (359.9999, 0, 359.9999, 0.0001),
    # forward: as given, however wide
    (170, 190, 170, 20), (-170, 170, -170, 340), (10, 350, 10, 340), (0, 359.99, 0, 359.99),
    (0, 360, 0, 360), (-180, 180, -180, 360),
    # one longitude
    (0, 0, 0, 0), (360, 360, 360, 0), (-180, -180, -180, 0), (180, 180, 180, 0), (0.0, -0.0, 0, 0),
]
MIXED = [(-10, 190), (190, -10), (-10, 350), (359.9, -0.1), (-180, 360), (360, -180), (-1e-9, 180.001)]
REVERSED_CIRCLE = [(360, 0), (360, -0.0), (180, -180)]


@pytest.mark.parametrize("lon0, lon1, west, width", ARCS)
def test_bbox_arc_follows_the_specification(lon0, lon1, west, width):
    got_west, got_east = SA.bbox_arc(lon0, lon1)
    assert got_west == west and got_east - got_west == pytest.approx(width, abs=1e-9)


def test_bbox_arc_for_every_pair_of_whole_degrees():
    """Exact integers. Forward pairs keep their span; a reversed pair is the
    short way between the two meridians."""
    for low in (-180, 0):
        for lon0 in range(low, low + 361, 4):
            for lon1 in range(low, low + 361, 3):
                if lon0 - lon1 == 360:
                    with pytest.raises(ValueError, match="full circle"):
                        SA.bbox_arc(lon0, lon1)
                    continue
                west, east = SA.bbox_arc(lon0, lon1)
                assert {west % 360, east % 360} == {lon0 % 360, lon1 % 360}
                if lon0 <= lon1:
                    assert (west, east) == (lon0, lon1)
                else:
                    apart = abs(math.remainder(lon0 - lon1, 360))
                    assert east - west == apart <= 180
                    if apart == 180:
                        assert (west, east) == (lon1, lon0)


def test_bbox_arc_at_180_degrees_ignores_rounding():
    seen = set()
    for tenths in range(0, 1801):
        lon1, lon0 = tenths / 10, (tenths + 1800) / 10
        seen.add(lon0 - lon1 > 180)
        assert SA.bbox_arc(lon0, lon1) == (lon1, lon0)
        if lon0 + 1e-6 <= 360:
            assert SA.bbox_arc(lon0 + 1e-6, lon1)[0] == lon0 + 1e-6
    assert seen == {True, False}                        # rounding did go both ways


@pytest.mark.parametrize("lon0, lon1", MIXED + REVERSED_CIRCLE)
def test_ambiguous_bbox_longitudes_are_rejected(client, no_selection, lon0, lon1):
    for lat1 in (10, 14):
        r = client.get("/api/tide", params={"lon0": lon0, "lon1": lon1, "lat0": 10, "lat1": lat1})
        assert r.status_code == 400
        want = "same longitude convention" if (lon0, lon1) in MIXED else "lon0=0&lon1=360 or lon0=-180&lon1=180"
        assert want in r.json()["detail"]


# ---------- /api/tide bbox: which nodes ----------

@pytest.fixture(scope="module")
def tpxo_adapter():
    return _adapter(LON)


@pytest.mark.parametrize("lon0, lon1, west, width", ARCS + [
    (0.01, 0.1, 0.01, 0.09), (0.017, 0.1, 0.017, 0.083), (0.02, 359.98, 0.02, 359.96), (100.0123, 100.0123, 100.0123, 0),
    (-179.99, 179.99, -179.99, 359.98), (0.05, 359.96, 0.05, 359.91)])
def test_bbox_covers_exactly_the_requested_arc(tpxo_adapter, lon0, lon1, west, width):
    west = west - 360 if west > 180 else west           # keeps the reference within its turns
    expected = arc_nodes(LON, west, west + width)
    assert len(expected) == len(set(expected))
    for sample in (1, 5, 7):
        got = tpxo_adapter.bbox_indices(*SA.bbox_arc(lon0, lon1), 0, 0, sample=sample, halo=TOL)[1]
        assert got.tolist() == expected[::sample]


def test_bbox_ends_agree_with_the_nearest_node_in_the_seam_cell(tpxo_adapter):
    ends = np.unique(np.concatenate([np.linspace(-0.05, 0.05, 41), [0.016664, 0.016665, 1 / 60, 0.0166626, 0.0166646]]))
    near = tpxo_adapter.nearest_lon(ends, TOL, default_tol=True)
    axis = [x + turn for turn in (-360, 0) for x in LON]
    for x, i in zip(ends, near):
        for other in (x, x + 0.004, x + 0.1, x + 3):    # x as the west end, then as the east end
            for west, east, position in ((x, other, 0), (2 * x - other, x, -1)):
                got = tpxo_adapter.bbox_indices(west, east, 0, 0, halo=TOL)[1].tolist()
                inside = [k % len(LON) for k, node in enumerate(axis) if west <= node <= east]
                assert i in got and len(got) == len(set(got)) and set(inside) <= set(got)
                assert circular(LON[got[position]], x) <= 0.0166688
    # Not a wider halo elsewhere: 1e-6 beyond the halo of an ordinary node is outside.
    for k in (FIRST + 1, 5000, LAST - 1):
        edge = LON[k] + TOL + 1e-6
        assert tpxo_adapter.bbox_indices(edge, edge + 1, 0, 0, halo=TOL)[1][0] == k + 1
        assert tpxo_adapter.bbox_indices(LON[k] - 1, LON[k] - TOL - 1e-6, 0, 0, halo=TOL)[1][-1] == k - 1


# Two spellings of one arc, and the arc.
EQUIVALENT = [((170, -170), (170, 190), (170, 190)), ((350, 10), (-10, 10), (-10, 10)),
              ((179, -179), (179, 181), (179, 181)), ((359.99, 0.01), (-0.01, 0.01), (-0.01, 0.01)),
              ((360, 10), (0, 10), (0, 10))]


def _box(client, lon0, lon1, lat0=8, lat1=10, sample=1, **params):
    return client.get("/api/tide", params={"lon0": lon0, "lon1": lon1, "lat0": lat0, "lat1": lat1,
                                           "sample": sample, "start": "2023-07-25", **params})


def _signed(nodes):
    return [LON[i] - 360 if LON[i] > 180 else LON[i] for i in nodes]


@pytest.mark.parametrize("given, same, arc", EQUIVALENT)
@pytest.mark.parametrize("sample", [1, 5, 7])
def test_bbox_endpoint_across_the_seam_and_180(client, given, same, arc, sample):
    r = _box(client, *given, sample=sample)
    nodes = arc_nodes(LON, *arc)[::sample]
    rows = [8.0] if sample > 1 else [8.0, 10.0]
    assert r.status_code == 200
    assert r.json()["longitude"] == pytest.approx(_signed(nodes) * len(rows), abs=1e-9)
    assert r.json()["latitude"] == [y for y in rows for _ in nodes]
    assert _box(client, *same, sample=sample).content == r.content
    assert _box(client, *given, lat0=10, lat1=8, sample=sample).content == r.content
    # Row 40N has an invalid node next to 0: omitted, not zero.
    masked = _box(client, *given, lat0=39.98, lat1=40.02, sample=sample).json().get("longitude", [])
    assert masked == pytest.approx(_signed([i for i in nodes if i != INVALID[1]]), abs=1e-9)


@pytest.mark.parametrize("west, east", [(-0.1, 0.1), (0, 0.1), (0, 0), (359.9, 360), (179.9, 180), (190, 190.2)])
def test_bbox_ends_in_either_order_up_to_180_degrees(client, west, east):
    r = _box(client, west, east)
    nodes = arc_nodes(LON, west - 360, east - 360) if west > 180 else arc_nodes(LON, west, east)
    assert r.json()["longitude"] == pytest.approx(_signed(nodes) * 2, abs=1e-9)
    assert _box(client, east, west).content == r.content


def test_swapping_the_ends_of_a_wide_bbox_gives_the_other_side(client):
    wide, narrow = (_box(client, *ends, lat0=10, lat1=10).json()["longitude"] for ends in ((10, 350), (350, 10)))
    assert wide == pytest.approx(_signed(arc_nodes(LON, 10, 350)), abs=1e-9)
    assert narrow == pytest.approx(_signed(arc_nodes(LON, -10, 10)), abs=1e-9)


def test_bbox_data_follow_the_indices_across_the_seam(tpxo_adapter):
    for west, east in ((-0.1, 0.1), (359.9, 360.1), (0.016664, 0.1)):
        for sample in (1, 2, 5):
            sub, cells = QP.plan_bbox(tpxo_adapter, west, east, 0, 1 / 30, sample=sample, halo=TOL)
            hc = np.asarray(tpxo_adapter.hc(sub, "z"))[..., 0]
            columns = arc_nodes(LON, west - 360 * (west > 180), east - 360 * (west > 180))[::sample]
            rows = [0, 1][::sample]
            assert [_node(x.real, x.imag) for x in hc.ravel()] == [(j, i) for j in rows for i in columns]
            assert cells == len(rows) * len(columns)


# ---------- /api/tide: point or bbox ----------

@pytest.mark.parametrize("lon0, lon1", [
    (179.99, -179.99), (-179.99, 179.99), (359.99, 0.01), (0.01, 359.99), (0.01, -0.01), (-0.01, 0.01), (120.02, 120)])
def test_a_bbox_under_one_cell_is_the_point_lon0_lat0(client, predicted, lon0, lon1):
    r = _box(client, lon0, lon1, lat0=10.01, lat1=9.99, end="2023-07-25T03")
    wide = lon1 - lon0 > 1                              # forward pairs keep their 359.98 degrees
    assert len(r.json()["time"]) == (1 if wide else 4)
    assert predicted == ([] if wide else [(int(np.argmin(np.abs(LAT - 10))), nearest(LON, lon0))])


@pytest.mark.parametrize("extra", [{"lon1": 190}, {"lon1": -180}, {"lat1": 40}])
def test_one_end_alone_is_a_point_query(client, predicted, extra):
    r = client.get("/api/tide", params={"lon0": -10, "lat0": 10, "start": "2023-07-25", "end": "2023-07-25T03", **extra})
    assert r.status_code == 200 and len(r.json()["z"]) == 4
    assert predicted == [(int(np.argmin(np.abs(LAT - 10))), nearest(LON, -10))]


# ---------- /api/tide bbox: limits ----------

@pytest.fixture
def planned(client, monkeypatch):
    """Runs a bbox request up to the planner; returns the arc it was given."""
    import tide_app
    calls = []

    def stop(adapter, lon0, lon1, lat0, lat1, sample, **kwargs):
        calls.append((lon0, lon1, lat0, lat1))
        raise QP.EmptyBboxError("stop")
    monkeypatch.setattr(tide_app, "plan_bbox", stop)

    def get(lon0, lon1, lat0, lat1):
        calls.clear()
        r = client.get("/api/tide", params={"lon0": lon0, "lon1": lon1, "lat0": lat0, "lat1": lat1})
        return r.status_code, r.json()["detail"], (calls or [None])[0]
    return get


def test_bbox_area_limit_cuts_eastward_from_the_west_end(planned):
    for given, used in (
            # across 180 or 0
            ((170, -170, 0, 10), (170, 190, 0, 10)), ((350, 50, 0, 41), (350, 395, 0, 41)),
            ((150, -150, 0, 41), (150, 195, 0, 41)), ((150, -150, 41, 0), (150, 195, 0, 41)),
            ((170, -170, -60, 60), (170, 190, -60, -15)),
            # full or nearly full circle
            ((-180, 180, -60, 60), (-180, -135, -60, -15)), ((0, 360, -60, 60), (0, 45, -60, -15)),
            ((-180, 180, 0, 5), (-180, 180, 0, 5)), ((-170, 170, 0, 4), (-170, 170, 0, 4)),
            ((0, 359.99, 0, 50), (0, 45, 0, 45)),
            # ordinary
            ((300, 360, 0, 50), (300, 345, 0, 45)), ((350, 360, 0, 50), (350, 360, 0, 50)),
            ((10, 30, -60, 60), (10, 30, -60, -15)), ((0, 0, -88, 88), (0, 0, -88, 88))):
        assert planned(*given) == (400, "stop", used)


def _spellings(west, width):
    """Every accepted lon0, lon1 for the arc, from exact decimals: signed,
    0-360, and reversed across 0 or 180, each rounded once to a double."""
    ends = [(a, b) for a in (west, west - 360, west + 360) for b in (a + width, a + width - 360, a + width + 360)]
    return [(float(a), float(b)) for a, b in ends
            if (min(a, b) >= -180 and max(a, b) <= 180 or min(a, b) >= 0 and max(a, b) <= 360)
            and (a <= b if b == a + width else 180 < a - b < 360)]


@pytest.mark.parametrize("width, height, delta, cut", [
    # 2025 square degrees, exactly, just below, and just above
    *[(w, h, d, d > 0) for w, h in (("32.4", "62.5"), ("45", "45"), ("22.5", "90"), ("50", "40.5"), ("90", "22.5"))
      for d in (0, -1, 1)],
    # 45 degrees: over in one direction only is not a cut below 2025
    ("45", "44.9", 1, False), ("44.9", "45", 1, False)])
def test_bbox_limits_do_not_depend_on_the_spelling(width, height, delta, cut, client):
    import tide_app
    width, height, delta = D(width), D(height), D(delta) / 10**9
    seen = set()
    for tenths in range(-1800, 3600, 7):
        spelled = _spellings(D(tenths) / 10, width + delta)
        for ends in spelled:
            west, east = SA.bbox_arc(*ends)
            for south in (D(-90), D("-50"), D("-33.3"), D("-0.1")):
                seen.add(tide_app.over_area_limit(east - west, float(south + height + delta) - float(south)))
    assert seen == {cut}


CELL = D(1) / 30


@pytest.mark.parametrize("width, height, point", [
    (0, 0, True), (CELL, 0, False), (0, CELL, False), (CELL, CELL, False),
    (CELL - D("1e-9"), CELL - D("1e-9"), True), (CELL - D("1e-11"), 0, True),
    (CELL + D("1e-9"), 0, False), (0, CELL + D("1e-9"), False), (CELL - D("1e-9"), CELL, False)])
def test_one_cell_does_not_depend_on_the_spelling(client, width, height, point):
    import tide_app
    seen = set()
    for tenths in range(-1800, 3600, 3):
        for west in (D(tenths) / 10, D(tenths) / 10 - D(width) / 2):
            for ends in _spellings(west, D(width)):
                a, b = SA.bbox_arc(*ends)
                for south in (D(-90), D(-30), D("0.1"), D("89.9")):
                    seen.add(tide_app.below_one_cell(b - a, abs(float(south + D(height)) - float(south))))
    assert seen == {point}


# Boxes of exactly 32.4 x 62.5 = 2025 square degrees, in two spellings.
AT_AREA_LIMIT = [((-0.1, 32.3), (359.9, 32.3)), ((327.7, 0.1), (-32.3, 0.1)), ((170.1, -157.5), (170.1, 202.5))]
ONE_CELL = [((-0.016666666666666666, 0.016666666666666666), (359.98333333333335, 0.016666666666666666)),
            ((179.98333333333332, -179.98333333333332), (179.98333333333332, 180.01666666666668))]


def test_a_bbox_at_the_area_limit_is_not_cut(planned):
    for spellings in AT_AREA_LIMIT:
        for lon0, lon1 in spellings:
            west, east = SA.bbox_arc(lon0, lon1)
            for lat0, lat1 in ((-50, 12.5), (12.5, -50)):
                assert planned(lon0, lon1, lat0, lat1)[2] == (west, east, -50, 12.5)
            assert planned(lon0, lon1, -50, 12.500001)[2] == (west, east, -50, -5)       # over it
            assert planned(lon0, lon1, -50, 12.499999)[2] == (west, east, -50, 12.499999)
    for lon0, lon1 in ((-0.1, 44.9), (359.9, 44.9), (170.1, -144.9)):                    # 45 degrees
        west, east = SA.bbox_arc(lon0, lon1)
        assert planned(lon0, lon1, -32.7, 12.3)[2] == (west, east, -32.7, 12.3)
        cut = planned(lon0, lon1 + 1e-6, -32.7, 12.300001)[2]
        assert cut == (west, west + 45, -32.7, -32.7 + 45)


@pytest.mark.parametrize("lon0, lon1, cells", [
    (-180, 180, 10800), (0, 360, 10800), (0, 359.99, 10800), (170, -170, 601), (350, 10, 601), (100, 110, 301)])
def test_the_cap_is_applied_before_any_read(client, no_selection, monkeypatch, lon0, lon1, cells):
    import src.config as config
    monkeypatch.setattr(config, "MAX_BBOX_CELLS", cells - 1)
    r = _box(client, lon0, lon1, lat0=10, lat1=11)
    assert r.status_code == 400 and f"{cells} output cells" in r.json()["detail"]


# ---------- the real stores ----------

@pytest.mark.parametrize("name", ["tpxo10", "tpxo9"])
def test_real_store(name):
    path = ROOT / "data" / f"{name}.zarr"
    if not path.exists():
        pytest.skip(f"{name}.zarr not present")
    adapter = SA.open_store(str(path))
    assert np.allclose(adapter.lon, LON, rtol=0, atol=1e-12)
    raw = zarr.open(str(path), "r")
    m2 = adapter.constituents.index("m2")
    lats = np.arange(-88, 89, 2)
    lons = np.concatenate([np.arange(-180, 180, 2), [float(x) for x in QUERIES]])
    expected = np.array([nearest(LON, x) for x in lons])
    # The global grid by index, then the values along one parallel.
    grid = adapter.sel_points(np.tile(lons, len(lats)), np.repeat(lats, len(lons)), TOL, default_tol=True)
    assert np.array_equal(grid[adapter.lon_name].values, np.tile(adapter.lon[expected], len(lats)))
    j = int(np.argmin(np.abs(adapter.lat + 30)))
    hc = np.ma.filled(adapter.hc(adapter.sel_points(lons, [-30] * len(lons), TOL, ["m2"], True), "z"), np.nan)[:, 0]
    if name == "tpxo10":
        value = 1e-3 * (raw["z_Re"].oindex[j, expected, m2] + 1j * raw["z_Im"].oindex[j, expected, m2])
        value[raw["z_flag"].oindex[j, expected] == SA.FLAG_INVALID] = np.nan
    else:
        value = raw["z_amp"].oindex[j, expected, m2] * np.exp(-1j * np.deg2rad(raw["z_ph"].oindex[j, expected, m2]))
    assert np.allclose(hc, value, rtol=0, atol=1e-9, equal_nan=True) and np.isfinite(hc).sum() > 100


@pytest.mark.parametrize("lat0, lat1", [(-0.2, 0.0), (51.4, 51.5)])     # both cross land
@pytest.mark.parametrize("name", ["tpxo10", "tpxo9"])
def test_real_store_bbox_across_the_seam_and_180(name, lat0, lat1):
    path = ROOT / "data" / f"{name}.zarr"
    if not path.exists():
        pytest.skip(f"{name}.zarr not present")
    adapter = SA.open_store(str(path))
    raw = zarr.open(str(path), "r")
    m2 = adapter.constituents.index("m2")
    nulls = values = 0
    rows = np.flatnonzero((adapter.lat >= lat0 - TOL) & (adapter.lat <= lat1 + TOL))
    for given, same, (west, east) in EQUIVALENT:
        for sample in (1, 5, 7):
            subs = [QP.plan_bbox(adapter, *SA.bbox_arc(*pair), lat0, lat1, sample, ["m2"], TOL)[0]
                    for pair in (given, same)]
            columns = np.array(arc_nodes(LON, west, east)[::sample])
            for sub in subs:
                assert np.array_equal(sub[adapter.lon_name].values, adapter.lon[columns])
                hc = np.ma.filled(adapter.hc(sub, "z"), np.nan)[..., 0]
                at = (rows[::sample], columns, m2)
                if name == "tpxo10":
                    value = 1e-3 * (raw["z_Re"].oindex[at] + 1j * raw["z_Im"].oindex[at])
                    value[raw["z_flag"].oindex[at[:2]] == SA.FLAG_INVALID] = np.nan
                else:
                    value = raw["z_amp"].oindex[at] * np.exp(-1j * np.deg2rad(raw["z_ph"].oindex[at]))
                assert np.allclose(hc, value, rtol=0, atol=1e-9, equal_nan=True)
                nulls, values = nulls + np.isnan(hc).sum(), values + np.isfinite(hc).sum()
    assert nulls > 0 and values > 0


@pytest.mark.parametrize("name", ["tpxo10", "tpxo9"])
def test_real_store_bbox_at_a_limit_in_every_spelling(client, monkeypatch, name):
    path = ROOT / "data" / f"{name}.zarr"
    if not path.exists():
        pytest.skip(f"{name}.zarr not present")
    import src.config as config
    monkeypatch.setattr(config, "adapter", SA.open_store(str(path)))
    lat_axis, lon_axis = config.adapter.lat, config.adapter.lon
    raw, m2 = zarr.open(str(path), "r"), config.adapter.constituents.index("m2")

    def get(ends, lat0, lat1, sample):
        r = client.get("/api/tide", params={
            "lon0": ends[0], "lon1": ends[1], "lat0": lat0, "lat1": lat1, "sample": sample, "constituent": "m2",
            "start": "2023-07-25", "end": "2023-07-25T03"})
        assert r.status_code == 200
        return r

    def check(spellings, lat0, lat1, sample, north):
        """Same reply for each spelling, on the nodes of west..east, lat0..north."""
        replies = [get(ends, *lats, sample) for ends in spellings for lats in ((lat0, lat1), (lat1, lat0))]
        assert len({r.content for r in replies}) == 1
        body = replies[0].json()
        west, east = SA.bbox_arc(*spellings[0])
        turn = 360 if west > 180 else 0
        columns = np.array(arc_nodes(LON, west - turn, east - turn)[::sample])
        rows = np.flatnonzero((lat_axis >= lat0 - TOL) & (lat_axis <= north + TOL))[::sample]
        lons = [lon_axis[i] - 360 if lon_axis[i] > 180 else lon_axis[i] for i in columns]
        if name == "tpxo10":
            valid = raw["z_flag"].oindex[rows, columns] != SA.FLAG_INVALID
        else:
            valid = np.isfinite(raw["z_amp"].oindex[rows, columns, m2])
        got = list(zip(body["longitude"], body["latitude"]))
        assert got == [(x, y) for y, row in zip(lat_axis[rows], valid) for x, ok in zip(lons, row) if ok]
        assert len(body["time"]) == 1
        for k in range(0, len(got), max(1, len(got) // 5)):
            point = client.get("/api/tide", params={"lon0": got[k][0], "lat0": got[k][1], "constituent": "m2",
                                                    "start": "2023-07-25", "end": "2023-07-25T03"}).json()
            assert body["z"][k] == pytest.approx(point["z"][0], abs=1e-6)
        return len(got)

    whole = check(AT_AREA_LIMIT[0], -50, 12.5, 30, 12.5)
    cut = check(AT_AREA_LIMIT[0], -50, 12.500001, 30, -5)
    assert (whole, cut < whole) == (1095, True)
    for spellings in AT_AREA_LIMIT[1:]:
        check(spellings, -50, 12.5, 30, 12.5)
    for spellings in ONE_CELL:
        assert check(spellings, -30, -30, 1, -30) == 2
        for lon0, lon1 in spellings:                    # just under one cell: a time series at lon0
            body = get((lon0, lon1 - 1e-9), -30, -30, 1).json()
            assert (len(body["time"]), len(body["longitude"])) == (4, 1)
