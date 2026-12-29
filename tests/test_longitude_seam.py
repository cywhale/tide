"""Circular longitude on the real TPXO axis (v0.3.5).

The synthetic store has the 10800 longitudes of both production stores: they
start at 0.033333 and end at 359.999996, so no node is at 0 or 360 and the
nearest one to 0 is the LAST. Its constants encode the node (`_node`), so each
test checks which cell was read, not only the status. Expected nodes come from
brute-force references here that share no code with the adapter.
"""
import json
import math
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
    """Reference: the nodes of the arc west..east, west first, each once."""
    found = sorted((x + turn, i) for turn in (-360, 0, 360) for i, x in enumerate(axis)
                   if west - halo <= x + turn <= east + halo)
    return list(dict.fromkeys(i for _, i in found))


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
            return {}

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
    """Fails the test if a request reaches the store."""
    import src.config as config
    for name in ("sel_point", "sel_points", "isel_grid"):
        monkeypatch.setattr(config.adapter, name, lambda *a, **k: pytest.fail("the store was read"), raising=False)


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
    assert adapter.nearest_lon([middle - 1e-9, middle + 1e-9], TOL).tolist() == [LAST, FIRST]
    # A tie goes east, inside the ring and at the seam, as pandas does.
    exact = _adapter(np.arange(360.0))
    assert exact.nearest_lon([10.5, 359.5, -0.5], 0.5).tolist() == [11, 0, 0]
    assert exact.ds.indexes["lon_z"].get_indexer([10.5], method="nearest").tolist() == [11]


def test_the_whole_circle_is_covered_by_the_default_tolerance():
    adapter = _adapter(LON)
    q = np.concatenate([np.linspace(-0.05, 0.05, 20001), (LON[:-1] + LON[1:]) / 2])
    assert adapter.nearest_lon(q, TOL).min() >= 0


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


# ---------- /api/tide bbox ----------

BOXES = [(-0.1, 0.1), (0, 0.1), (-0.1, 0), (0, 0), (360, 360), (359.9, 360), (359.9, 359.99), (0.01, 0.1),
         (0.017, 0.1), (0.016664, 0.016664), (0.016666666666666666, 0.016666666666666666), (-180, -180), (180, 180),
         (-180, -179.9), (179.9, 180), (170, 190), (190, 200), (-170, -160), (-180, 180), (0, 360), (0, 359.99),
         (0.02, 359.98), (-179.99, 179.99), (100, 100), (100.0123, 100.0123), (-20, 10)]


@pytest.fixture(scope="module")
def tpxo_adapter():
    return _adapter(LON)


@pytest.mark.parametrize("west, east", BOXES)
def test_bbox_covers_exactly_the_requested_arc(tpxo_adapter, west, east):
    expected = arc_nodes(LON, west, east) or [nearest(LON, west)]
    for sample in (1, 5):
        got = tpxo_adapter.bbox_indices(west, east, 0, 0, sample=sample, halo=TOL)[1]
        assert got.tolist() == expected[::sample]


@pytest.mark.parametrize("west, east", [(-0.1, 0.1), (0, 0.1), (0, 0), (359.9, 360), (179.9, 180), (190, 190.2)])
def test_bbox_endpoint_returns_the_arc(client, west, east):
    def get(a, b):
        return client.get("/api/tide", params={"lon0": a, "lon1": b, "lat0": 10, "lat1": 12, "sample": 1,
                                               "start": "2023-07-25"})
    r = get(west, east)
    nodes = arc_nodes(LON, west, east)
    signed = [LON[i] - 360 if LON[i] > 180 else LON[i] for i in nodes]
    assert r.json()["longitude"] == pytest.approx(signed * 2, abs=1e-9)
    assert r.json()["latitude"] == [10.0] * len(nodes) + [12.0] * len(nodes)
    assert get(east, west).content == r.content         # the two ends may be given in either order


def test_bbox_data_follow_the_indices_across_the_seam(tpxo_adapter):
    sub, cells = QP.plan_bbox(tpxo_adapter, -0.1, 0.1, 0, 1 / 30, sample=2, halo=TOL)
    hc = np.asarray(tpxo_adapter.hc(sub, "z"))[..., 0]
    assert cells == 4 and [_node(x.real, x.imag) for x in hc.ravel()] == [
        (0, i) for i in arc_nodes(LON, -0.1, 0.1)[::2]]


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


def test_bbox_area_limit_uses_the_width_as_given(planned):
    for given, used in (((-180, 180, -60, 60), (-180, -135, -60, -15)), ((0, 360, -60, 60), (0, 45, -60, -15)),
                        ((-180, 180, 0, 5), (-180, 180, 0, 5)), ((300, 360, 0, 50), (300, 345, 0, 45)),
                        ((350, 360, 0, 50), (350, 360, 0, 50)), ((10, 30, -60, 60), (10, 30, -60, -15)),
                        ((170, -170, 0, 4), (-170, 170, 0, 4)),
                        ((0, 0, -88, 88), (0, 0, -88, 88))):
        assert planned(*given) == (400, "stop", used)


@pytest.mark.parametrize("lon0, lon1", [(-10, 350), (-10, 190), (359.9, -0.1), (-180, 360)])
def test_bbox_refuses_mixed_longitude_conventions(planned, lon0, lon1):
    status, detail, used = planned(lon0, lon1, 0, 4)
    assert status == 400 and "same longitude convention" in detail and used is None


def test_full_circle_is_capped_before_any_read(client, no_selection, monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "MAX_BBOX_CELLS", 10799)
    r = client.get("/api/tide", params={"lon0": -180, "lon1": 180, "lat0": 10, "lat1": 11, "sample": 1})
    assert r.status_code == 400 and "10800 output cells" in r.json()["detail"]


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
    grid = adapter.sel_points(np.tile(lons, len(lats)), np.repeat(lats, len(lons)), TOL)
    assert np.array_equal(grid[adapter.lon_name].values, np.tile(adapter.lon[expected], len(lats)))
    j = int(np.argmin(np.abs(adapter.lat + 30)))
    hc = np.ma.filled(adapter.hc(adapter.sel_points(lons, [-30] * len(lons), TOL, ["m2"]), "z"), np.nan)[:, 0]
    if name == "tpxo10":
        value = 1e-3 * (raw["z_Re"].oindex[j, expected, m2] + 1j * raw["z_Im"].oindex[j, expected, m2])
        value[raw["z_flag"].oindex[j, expected] == SA.FLAG_INVALID] = np.nan
    else:
        value = raw["z_amp"].oindex[j, expected, m2] * np.exp(-1j * np.deg2rad(raw["z_ph"].oindex[j, expected, m2]))
    assert np.allclose(hc, value, rtol=0, atol=1e-9, equal_nan=True) and np.isfinite(hc).sum() > 100
