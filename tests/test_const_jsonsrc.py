"""/api/tide/const `jsonsrc` never reaches the network.

Every request goes through `api`, which asserts that nothing was attempted at
the requests layer, in DNS, or on an outbound socket. Attempts are recorded
before they are refused, so code that swallows the refusal still fails here.
"""
import socket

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
INLINE = '{"longitude":[120.0],"latitude":[10.0]}'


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


def test_inline_json_is_not_accepted(api, selections):
    _assert_rejected(api({"jsonsrc": INLINE}))
    assert selections == []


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
