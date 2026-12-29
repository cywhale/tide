"""/api/tide/const `jsonsrc`: inline JSON only, and never the network.

Every request goes through `api`, which asserts that nothing was attempted at
the requests layer, in DNS, or on an outbound socket. Attempts are recorded
before they are refused, so code that swallows the refusal still fails here.
"""
import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import xarray as xr

from src import store_adapter as SA

GRID = 1.0 / 30.0
LON = np.concatenate([GRID * np.arange(4), 120.0 + GRID * np.arange(4), 360.0 - GRID * np.arange(4, 0, -1)])
LAT = 10.0 + GRID * np.arange(4)
CONS = ["m2", "k1", "o1"]
INVALID = (1, 5)            # (lat, lon) index of the flag==2 node

ERROR = {"Error": "Invalid jsonsrc. Expected inline JSON with longitude and latitude arrays."}


def _inline(lon, lat, **extra):
    return json.dumps({"longitude": lon, "latitude": lat, **extra})


def _padded(size):
    text = _inline([120.0], [10.0])
    return text + " " * (size - len(text))


def _raw(lon):
    """JSON text whose longitude array holds `lon` verbatim."""
    return '{"longitude":[%s],"latitude":[10.0]}' % lon


def _store(path):
    """Small tpxo10 store on 0..0.1, 120..120.1, and 359.87..359.97 E."""
    shape = (len(LAT), len(LON), len(CONS))
    rng = np.random.default_rng(1)
    dims = ("lat_z", "lon_z", "constituents")
    data = {}
    for var in ("z_Re", "z_Im"):
        data[var] = (dims, rng.integers(200, 2000, shape).astype(np.int32))
    for var in ("uz_Re", "uz_Im", "vz_Re", "vz_Im"):
        data[var] = (dims, rng.uniform(0.1, 1.0, shape).astype(np.float32))
    flag = np.zeros(shape[:2], np.uint8)
    flag[INVALID] = SA.FLAG_INVALID
    for var in ("z_flag", "uz_flag", "vz_flag"):
        data[var] = (dims[:2], flag.copy())
    xr.Dataset(data, coords={"lat_z": LAT, "lon_z": LON, "constituents": np.array(CONS, "<U3")},
               attrs={"tide_store_schema": SA.SCHEMA_TPXO10}).to_zarr(path, mode="w", consolidated=True)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    import tide_app
    path = tmp_path_factory.mktemp("const") / "tpxo10.zarr"
    _store(path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(path))
        with TestClient(tide_app.app, raise_server_exceptions=False) as c:
            yield c


@pytest.fixture
def network(monkeypatch):
    calls = []
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def refuse(layer, target):
        calls.append((layer, target))
        raise OSError(f"network disabled in this test: {layer}")

    def guarded(original):
        def call(self, address):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                refuse("socket", address)
            return original(self, address)
        return call

    monkeypatch.setattr(requests.sessions.Session, "request",
                        lambda self, method, url, **k: refuse("requests", url))
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: refuse("dns", host))
    monkeypatch.setattr(socket.socket, "connect", guarded(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded(connect_ex))
    return calls


@pytest.fixture
def api(client, network):
    def get(params, path="/api/tide/const"):
        response = client.get(path, params=params)
        assert network == []
        return response
    return get


@pytest.fixture
def selections(client, monkeypatch):
    """Records adapter point selections, the first step that touches the store."""
    import src.config as config
    calls = []
    original = config.adapter.sel_points
    monkeypatch.setattr(config.adapter, "sel_points",
                        lambda *a, **k: calls.append(a) or original(*a, **k), raising=False)
    return calls


def _assert_rejected(response):
    assert (response.status_code, response.json()) == (400, ERROR)


def test_network_guard_sees_every_layer(network):
    with pytest.raises(OSError):
        requests.get("http://127.0.0.1:9/")
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", 9))
    with socket.socket() as s, pytest.raises(OSError):
        s.connect(("127.0.0.1", 9))
    assert [layer for layer, _ in network] == ["requests", "dns", "socket"]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:9/points.json", "https://example.invalid/points.json",
    "HTTP://EXAMPLE.INVALID/", "  http://example.invalid/", "//example.invalid/points.json",
    "http://user:pw@example.invalid/", "http://[::1]:9/", "file:///points.json",
    "ftp://example.invalid/points.json", '"http://example.invalid/points.json"',
])
def test_url_is_rejected_without_network(api, selections, url):
    _assert_rejected(api({"jsonsrc": url}))
    _assert_rejected(api({"jsonsrc": url, "lon": "120", "lat": "10"}))
    assert selections == []


@pytest.mark.parametrize("text", [
    # not a JSON object
    "   ", "{bad", "null", "true", "120", "[120.0,10.0]", '"text"', _inline([120.0], [10.0]) + "x",
    # wrong shape
    "{}", '{"longitude":[120.0]}', '{"latitude":[10.0]}', _inline(120.0, 10.0), _inline("120", "10"),
    _inline([[120.0]], [[10.0]]), _inline({"a": 1}, {"a": 1}), _inline([120.0, 120.1], [10.0]), _inline([], []),
    # not finite numbers
    _inline(["120.0"], ["10.0"]), _inline([True], [True]), _inline([None], [10.0]),
    _raw("NaN"), _raw("Infinity"), _raw("-Infinity"), _raw("1e400"), _raw("9" * 400), _raw("9" * 5000),
    # nesting
    "[" * 4096 + "]" * 4096, '{"longitude":' + "[" * 4000 + "]" * 4000 + ',"latitude":[10.0]}',
    '{"a":' * 1300 + "1" + "}" * 1300,
    # ambiguous
    '{"longitude":[1.0],"longitude":[120.0],"latitude":[10.0]}',
    '{"longitude":[120.0],"latitude":[1.0],"latitude":[10.0]}',
    # one over each limit; the last is under 8192 characters but not bytes
    _inline([120.0] * 257, [10.0] * 257), _padded(8193), _inline([120.0], [10.0], name="x")[:-2] + "\u6f6e" * 2720 + '"}',
], ids=lambda text: text[:24])
def test_invalid_jsonsrc_is_a_fixed_400(api, selections, text):
    _assert_rejected(api({"jsonsrc": text}))
    _assert_rejected(api({"jsonsrc": text, "lon": "120", "lat": "10"}))     # no fallback
    assert selections == []


def test_error_does_not_echo_the_input(api):
    assert "MARKER" not in api({"jsonsrc": _inline(["MARKER"], [10.0])}).text


def test_overlong_input_is_rejected_before_parsing(api, monkeypatch):
    import tide_app
    parsed = []
    monkeypatch.setattr(tide_app, "json", SimpleNamespace(
        loads=lambda text, **k: parsed.append(len(text)) or json.loads(text, **k)))
    _assert_rejected(api({"jsonsrc": _padded(8193)}))
    assert parsed == []
    assert api({"jsonsrc": _padded(8192)}).status_code == 200
    assert parsed == [8192]


def test_repeated_jsonsrc_parameter_is_rejected(api, selections):
    good = _inline([120.0], [10.0])
    for pair in ((good, good), (good, ""), ("", good), ("", "")):
        _assert_rejected(api([("jsonsrc", v) for v in pair] + [("lon", "120"), ("lat", "10")]))
    assert selections == []


def test_internal_errors_are_not_reported_as_bad_input(api, client, monkeypatch):
    import src.config as config

    def broken(*args, **kwargs):
        raise ValueError("adapter bug")
    monkeypatch.setattr(config.adapter, "sel_points", broken, raising=False)
    assert api({"jsonsrc": _inline([120.0], [10.0])}).status_code == 500


# ---------- valid inline JSON behaves exactly like lon/lat ----------

POINTS = {
    "single": ([120.0], [10.0]),
    "several": ([120.0, 120.1, 0.1], [10.0, 10.1, 10.0]),
    "negative longitude": ([-0.1, 120.0], [10.0, 10.0]),
    "near zero": ([0.0, 0.001, 0.016], [10.0, 10.0, 10.0]),
    "duplicates": ([120.0, 120.0], [10.0, 10.0]),
    "invalid node": ([float(LON[INVALID[1]]), 120.0], [float(LAT[INVALID[0]]), 10.0]),
    "integers": ([120, 0], [10, 10]),
    "maximum points": ([120.0] * 256, [10.0] * 256),
}


def _both(api, lon, lat, **params):
    inline = api({**params, "jsonsrc": _inline(lon, lat)})
    lonlat = api({**params, "lon": ",".join(map(str, lon)), "lat": ",".join(map(str, lat))})
    assert inline.status_code == lonlat.status_code
    assert inline.content == lonlat.content
    return inline


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("mode", [None, "list", "row", "long", "object"])
def test_inline_equals_lonlat(api, points, mode):
    params = {"append": "z,u,v", "complex": "amp,ph,hc", **({"mode": mode} if mode else {})}
    assert _both(api, *POINTS[points], **params).status_code == 200


@pytest.mark.parametrize("params", [
    {"constituent": "m2"}, {"append": "u"}, {"complex": "hc"}, {"tol": 0.25}, {"mode": "row,nearest"}])
def test_inline_equals_lonlat_for_other_options(api, params):
    assert _both(api, [120.0, 120.1], [10.0, 10.1], **params).status_code == 200


def test_out_of_range_and_uncovered_points_are_rejected(api):
    for lon, lat, message in (([500.0], [10.0], SA.COORDINATE_ERROR), ([1e300], [10.0], SA.COORDINATE_ERROR),
                              ([60.0], [10.0], "outside the tide grid")):
        response = _both(api, lon, lat)
        assert response.status_code == 400 and message in response.json()["detail"]


def test_valid_jsonsrc_wins_over_lonlat_and_ignores_other_keys(api):
    params = {"constituent": "m2", "mode": "row"}
    expected = api({**params, "lon": "120", "lat": "10"}).content
    text = _inline([120.0], [10.0], name="station", id=7)
    assert api({**params, "jsonsrc": text, "lon": "bad", "lat": "10.1"}).content == expected


def test_openapi_describes_inline_json_only(api):
    schema = api({}, "/api/swagger/tide/openapi.json").json()
    params = {p["name"]: p for p in schema["paths"]["/api/tide/const"]["get"]["parameters"]}
    assert schema["info"]["version"] == "1.1.0"
    assert "request" not in params
    assert "valid URL" not in params["jsonsrc"]["description"]
    # Only lon/lat are prefilled, so "Try it out" sends one coordinate source.
    assert "example" not in json.dumps(params["jsonsrc"]["schema"]) and "example" not in params["jsonsrc"]
    assert params["lon"]["schema"]["example"] and params["lat"]["schema"]["example"]


def test_lonlat_still_works_without_or_with_empty_jsonsrc(api):
    points = {"lon": "120,120.1", "lat": "10,10.1", "constituent": "m2", "mode": "row"}
    plain = api(points)
    assert plain.status_code == 200 and len(plain.json()) == 2
    assert api({**points, "jsonsrc": ""}).content == plain.content


def test_lonlat_errors_are_unchanged(api):
    for params, message in (
            ({}, "Both 'lon' and 'lat' parameters must be provided, otherwise use 'jsonsrc' as input"),
            ({"lon": "a", "lat": "1"}, "Check your input format should be comma-separated values"),
            ({"lon": "1,2", "lat": "1"}, "Check your input of lon/lat should be in equal length")):
        r = api(params)
        assert (r.status_code, r.json()) == (400, {"Error": message})
