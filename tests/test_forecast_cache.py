"""/api/tide/forecast (v0.3.6): time zones, dates, and events in zones that are
not whole hours. No request leaves the machine.
"""
import copy
from datetime import datetime, timedelta

import pytest
import requests

import src.tide_forecast as tf
from test_api_golden_rollback import _build_stores

FORMAT = "Invalid tz format. Use ±HH:MM or numeric hours."
RANGE = "Invalid tz. It must be between -12:00 and +14:00."
MISSING = object()
PHASE = {"day": 31, "month": 12, "phase": "Last Quarter", "time": "02:59", "year": 2026}
DATA = {"closestphase": PHASE, "curphase": "Waning Gibbous", "fracillum": "67%",
        "moondata": [{"phen": "Set", "time": "10:29"}, {"phen": "Rise", "time": "22:47"}],
        "sundata": [{"phen": "Rise", "time": "06:28"}, {"phen": "Set", "time": "17:11"}]}


def usno(**changes):
    """A complete USNO reply with some fields of `data` changed or removed."""
    data = {**copy.deepcopy(DATA), **changes}
    return {"properties": {"data": {k: v for k, v in data.items() if v is not MISSING}}}


class Reply:
    def __init__(self, body, status_code=200):
        self.body, self.status_code = body, status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url: https://secret-host/?coords=1,2")

    def json(self):
        if self.body is ValueError:
            raise requests.exceptions.JSONDecodeError("secret-host", "x", 0)
        return self.body


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    import tide_app
    store = _build_stores(tmp_path_factory.mktemp("forecast"))[1]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(store))
        with TestClient(tide_app.app, raise_server_exceptions=False) as c:
            yield c


@pytest.fixture
def ask(client, monkeypatch):
    """ask(reply, **params): a forecast while USNO answers `reply`; ask.calls has
    the parameters USNO was sent."""
    monkeypatch.setattr(tf, "_usno_cache", {})

    def ask(answer=None, **params):
        def get(url, params, timeout):
            ask.calls.append(params)
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, Reply) else Reply(usno() if answer is None else answer)
        monkeypatch.setattr(tf.requests, "get", get)
        params = {"lon": 120.1, "lat": 10.1, "date": "2026-12-29", "tz": "+08:00", **params}
        return client.get("/api/tide/forecast", params={k: v for k, v in params.items() if v is not None})
    ask.calls = []
    return ask


# ---------- time zones ----------

@pytest.mark.parametrize("tz, label", [
    ("-12:00", "-12:00"), ("+14:00", "+14:00"), ("-12", "-12:00"), ("14", "+14:00"), ("14.0", "+14:00"),
    ("+05:30", "+05:30"), ("+05:45", "+05:45"), ("-03:30", "-03:30"), ("-00:30", "-00:30"), ("+13:59", "+13:59"),
    ("8", "+08:00"), ("-8", "-08:00"), ("8:00", "+08:00"), ("5.5", "+05:30"), ("5.75", "+05:45"), ("-3.5", "-03:30"),
    ("0", "+00:00"), ("+00:00", "+00:00"), ("-00:00", "+00:00"), ("Z", "+00:00"), ("", "+00:00"), (" 08:00", "+08:00"),
])
def test_legal_time_zones(ask, tz, label):
    reply = ask(tz=tz)
    assert reply.status_code == 200
    body = reply.json()
    assert label in body["meta"]["timezone"]
    assert body["days"][0]["local_date"] == f"2026-12-29T00:00:00{label}"


@pytest.mark.parametrize("tz, detail", [
    # legal notation, not a legal value: never clamped, and checked before rounding
    *((tz, RANGE) for tz in ("-12:01", "+14:01", "+15:00", "-13:00", "+23:59", "+99:00", "15", "-13", "14.001", "-12.001",
                             "14.0000001", "-12.0000001", "999", "-999", "1e3", "1e400", "-1e400", "inf", "-inf", "nan",
                             "+0800", "0530", "-0500")),
    # not legal notation: no carry
    *((tz, FORMAT) for tz in ("+08:60", "-05:99", "+08:65", "+11:60", "+8:0", "+08:000", "08:00:00", "+08:00Z", "UTC",
                              "Asia/Taipei", "CST", "abc", "+", ":", "8:", "+-8:00", "8,5", "+08:00\n8")),
])
def test_illegal_time_zones(ask, tz, detail):
    reply = ask(tz=tz)
    assert (reply.status_code, reply.json()) == (400, {"detail": detail})
    assert ask.calls == []


def test_the_limit_is_for_the_forecast_only(client):
    for offset in ("-12:01", "+14:01", "+23:59"):
        reply = client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, "start": "2026-12-29T14:10" + offset})
        assert reply.status_code == 200 and reply.json()["time"] == [f"2026-12-29T14:10:00{offset}"]


# ---------- dates ----------

@pytest.mark.parametrize("date, tz, expected", [
    ("0001-01-02", "+14:00", 200), ("9999-12-30", "-12:00", 200), ("1600-02-29", "0", 200),
    ("0001-01-01", "+14:00", 400), ("0001-01-01", "0", 400), ("0001-01-01", "-12:00", 400),
    ("9999-12-31", "+14:00", 400), ("9999-12-31", "0", 400), ("9999-12-31", "-12:00", 400),
    ("2026-02-29", "0", 400), ("2026-12-32", "0", 400), ("today", "0", 400), ("2026-12-29T00:00", "0", 400),
])
def test_dates(ask, date, tz, expected):
    reply = ask(date=date, tz=tz)
    assert reply.status_code == expected
    if expected == 400:
        assert reply.json() == {"detail": "Invalid date format. Use YYYY-MM-DD."}


# ---------- events ----------

@pytest.mark.parametrize("tz", ["+00:00", "+08:00", "+05:30", "+05:45", "-03:30", "+12:45", "-00:30", "5.51"])
def test_events_are_where_the_tide_turns(client, ask, tz):
    """/api/tide at the reported time gives the reported height, and less (more)
    half an hour before and after a HIGH (LOW). v0.3.5 was off by the minutes of
    the zone. tests/test_query_time.py checks /api/tide itself."""
    events = ask(tz=tz).json()["days"][0]["tide"]
    assert 2 <= len(events) <= 5

    def z(moment):
        return client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, "start": moment.isoformat()}).json()["z"][0]
    for event in events:
        moment = datetime.fromisoformat(event["time"])
        assert moment.date().isoformat() == "2026-12-29"
        sign = 1 if event["phen"] == "HIGH" else -1
        around = [z(moment + timedelta(minutes=m)) for m in (-30, 0, 30)]
        size = max(abs(value) for value in around)
        assert around[1] == pytest.approx(event["height"], abs=0.01 * size + 0.01)
        assert sign * around[1] > max(sign * around[0], sign * around[2])
