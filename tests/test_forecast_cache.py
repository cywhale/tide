"""/api/tide/forecast (v0.3.6): time zones, dates, events in zones that are not
whole hours, and what may be kept of a USNO reply. No request leaves the machine.
"""
import copy
import math
from datetime import datetime, timedelta

import pytest
import requests

import src.tide_forecast as tf
from test_api_golden_rollback import _build_stores

NO_STORE = ("no-store", "0")
CACHEABLE = (None, None)
FORMAT = "Invalid tz format. Use ±HH:MM or numeric hours."
RANGE = "Invalid tz. It must be between -12:00 and +14:00."
MISSING = object()
BELOW = "Object continuously below the Horizon"
PHASE = {"day": 31, "month": 12, "phase": "Last Quarter", "time": "02:59", "year": 2026}
DATA = {"closestphase": PHASE, "curphase": "Waning Gibbous", "fracillum": "67%",
        "moondata": [{"phen": "Set", "time": "10:29"}, {"phen": "Rise", "time": "22:47"}],
        "sundata": [{"phen": "Rise", "time": "06:28"}, {"phen": "Set", "time": "17:11"}]}


def usno(**changes):
    """A complete USNO reply with some fields of `data` changed or removed."""
    data = {**copy.deepcopy(DATA), **changes}
    return {"properties": {"data": {k: v for k, v in data.items() if v is not MISSING}}}


def phase(**changes):
    block = {**PHASE, **changes}
    return usno(closestphase={k: v for k, v in block.items() if v is not MISSING})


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


def headers(reply):
    return reply.headers.get("cache-control"), reply.headers.get("x-accel-expires")


# ---------- time zones ----------

@pytest.mark.parametrize("tz, label", [
    ("-12:00", "-12:00"), ("+14:00", "+14:00"), ("-12", "-12:00"), ("14", "+14:00"), ("14.0", "+14:00"),
    ("+05:30", "+05:30"), ("+05:45", "+05:45"), ("-03:30", "-03:30"), ("-00:30", "-00:30"), ("+13:59", "+13:59"),
    ("8", "+08:00"), ("-8", "-08:00"), ("8:00", "+08:00"), ("5.5", "+05:30"), ("5.75", "+05:45"), ("-3.5", "-03:30"),
    ("8.0", "+08:00"), ("+8", "+08:00"), ("08", "+08:00"), ("-08", "-08:00"), (" 8", "+08:00"), (".5", "+00:30"), ("5.", "+05:00"),
    ("14.0000000000000000", "+14:00"), ("5.5083", "+05:30"), ("5.51", "+05:31"), ("-0.001", "+00:00"),
    ("0", "+00:00"), ("+00:00", "+00:00"), ("-00:00", "+00:00"), ("Z", "+00:00"), ("", "+00:00"), (" 08:00", "+08:00"),
])
def test_legal_time_zones(ask, tz, label):
    reply = ask(tz=tz)
    assert reply.status_code == 200 and headers(reply) == CACHEABLE
    body = reply.json()
    assert label in body["meta"]["timezone"]
    assert body["days"][0]["local_date"] == f"2026-12-29T00:00:00{label}"


@pytest.mark.parametrize("tz, detail", [
    # legal notation, not a legal value: never clamped, and checked as written, not as a float
    *((tz, RANGE) for tz in ("-12:01", "+14:01", "+15:00", "-13:00", "+23:59", "+99:00", "15", "-13", "14.001", "-12.001",
                             "14.0000001", "-12.0000001", "14.0000000000000001", "-12.0000000000000001",
                             "14." + "0" * 60 + "1", "99", "-99")),
    # without a colon, four digits are neither hours nor an offset
    *((tz, FORMAT) for tz in ("+0800", "0800", " 0800", "-0500", "0530", "+0010", "0010", " 0010", "+0005", "-0012", "+0001",
                              "0000", "+0014", "+0008.0", "530", "+010", "999", "-999")),
    # nor is anything else that float() reads
    *((tz, FORMAT) for tz in ("1e1", "1e3", "1e400", "-1e400", "inf", "-inf", "Infinity", "nan", "1_0", "٨", "+٠٨:00", ".", "+.")),
    # not legal notation: no carry
    *((tz, FORMAT) for tz in ("+08:60", "-05:99", "+08:65", "+11:60", "+8:0", "+08:000", "08:00:00", "+08:00Z", "UTC",
                              "Asia/Taipei", "CST", "abc", "+", ":", "8:", "+-8:00", "8,5", "+08:00\n8")),
])
def test_illegal_time_zones(ask, tz, detail):
    reply = ask(tz=tz)
    assert (reply.status_code, reply.json()) == (400, {"detail": detail})
    assert ask.calls == [] and headers(reply) == CACHEABLE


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


@pytest.mark.parametrize("date", [None, ""])
def test_a_forecast_for_today_is_not_cached(ask, date):
    reply = ask(date=date)
    assert reply.status_code == 200 and headers(reply) == NO_STORE
    assert reply.json()["meta"]["status"] == ""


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


# ---------- USNO replies ----------

COMPLETE = {
    "normal": (usno(), 2, 2, 3),
    "error false beside data": ({**usno(), "error": False}, 2, 2, 3),
    "polar": (usno(sundata=[{"phen": BELOW, "time": None}], moondata=[{"phen": BELOW, "time": None}]), 0, 0, 3),
    "empty lists": (usno(sundata=[], moondata=[]), 0, 0, 3),
    "no phase fields": (usno(closestphase=MISSING, curphase=MISSING, fracillum=MISSING), 2, 2, 0),
    "phase fields null": (usno(closestphase=None, curphase=None, fracillum=None), 2, 2, 0),
    "leap day": (phase(year=2028, month=2, day=29), 2, 2, 3),
}
INVALID, INCOMPLETE = "USNO status: invalid response", "USNO status: incomplete data"
RISE, SET = DATA["sundata"]
BROKEN = {
    "root list": ([1], 0, 0, 0), "root null": (Reply(None), 0, 0, 0), "root {}": ({}, 0, 0, 0),
    "root string": ("x", 0, 0, 0), "error": ({"error": "secret-host"}, 0, 0, 0),
    "error beside data": ({**usno(), "error": "secret-host"}, 0, 0, 0),
    "properties null": ({"properties": None}, 0, 0, 0), "data null": ({"properties": {"data": None}}, 0, 0, 0),
    "data list": ({"properties": {"data": []}}, 0, 0, 0), "data {}": ({"properties": {"data": {}}}, 0, 0, 0),
}
PARTIAL = {
    "no moondata": (usno(moondata=MISSING), 2, 0, 3), "moondata null": (usno(moondata=None), 2, 0, 3),
    "sundata object": (usno(sundata={"a": 1}), 0, 2, 3), "row string": (usno(sundata=["x", RISE]), 1, 2, 3),
    "row null": (usno(moondata=[None]), 2, 0, 3), "row without phen": (usno(sundata=[{"time": "06:28"}, SET]), 1, 2, 3),
    "phen null": (usno(sundata=[{"phen": None, "time": "06:28"}]), 0, 2, 3),
    "phen number": (usno(sundata=[{"phen": 5, "time": "06:28"}]), 0, 2, 3),
    "row without time": (usno(sundata=[{"phen": "Rise"}]), 0, 2, 3),
    **{f"time {clock!r}": (usno(sundata=[{"phen": "Rise", "time": clock}, SET]), 1, 2, 3)
       for clock in ("0b:cd", "25:00", "06:61", 628, "", True, "06:28 ST", "06:28:61", "٠٦:٢٨")},
    "closestphase string": (usno(closestphase="x"), 2, 2, 2), "closestphase []": (usno(closestphase=[]), 2, 2, 2),
    "closestphase {}": (usno(closestphase={}), 2, 2, 2), "closestphase no phase": (phase(phase=MISSING), 2, 2, 2),
    "closestphase time": (phase(time="2x:00"), 2, 2, 2), "closestphase no time": (phase(time=MISSING), 2, 2, 2),
    "curphase number": (usno(curphase=3), 2, 2, 2), "fracillum number": (usno(fracillum=67), 2, 2, 2),
    # F9: a wrong type or value is never turned into a date
    **{f"{name} {value!r}": (phase(**{name: value}), 2, 2, 2)
       for name, values in {"year": (10**10, 10**30, 0, -1, 10000), "month": (13, 0, -1, 10**30), "day": (32, 0, 10**30)}.items()
       for value in values},
    **{f"{name} {value!r}": (phase(**{name: value}), 2, 2, 2)
       for name in ("year", "month", "day")
       for value in (True, False, 2.0, 2026.9, math.inf, math.nan, "2", None, [1], {}, MISSING)},
    "not a leap year": (phase(year=2027, month=2, day=29), 2, 2, 2),
}
FAILED = {
    "HTTP 503": (Reply({}, 503), "USNO status: HTTP 503"),
    "HTTP 400": (Reply({"error": "secret-host"}, 400), "USNO status: HTTP 400"),
    "not JSON": (Reply(ValueError), INVALID),
    "timeout": (requests.Timeout("secret-host"), "USNO status: request failed"),
    "connection": (requests.ConnectionError("secret-host"), "USNO status: request failed"),
}


def check(ask, answer, status, sun, moon, phase_fields):
    first, second = ask(answer), ask(answer)
    for reply in (first, second):
        assert reply.status_code == 200
        body = reply.json()
        [day] = body["days"]
        assert body["meta"]["status"] == status and "secret-host" not in reply.text
        assert len(day["tide"]) >= 2        # the tide does not depend on USNO
        assert (len(day["sun"] or []), len(day["moon"] or [])) == (sun, moon)
        assert sum(value is not None for value in (day["moonphase"] or {}).values()) == phase_fields
        assert headers(reply) == (NO_STORE if status else CACHEABLE)
    assert len(ask.calls) == (2 if status else 1) and len(tf._usno_cache) == (0 if status else 1)
    return first.json()["days"][0]


@pytest.mark.parametrize("name", COMPLETE)
def test_complete_replies_are_kept(ask, name):
    answer, *counts = COMPLETE[name]
    check(ask, answer, "", *counts)


@pytest.mark.parametrize("name", [*BROKEN, *PARTIAL])
def test_incomplete_replies_are_used_but_not_kept(ask, name):
    answer, *counts = {**BROKEN, **PARTIAL}[name]
    check(ask, answer, INVALID if name in BROKEN else INCOMPLETE, *counts)


@pytest.mark.parametrize("name", FAILED)
def test_failures_are_not_kept(ask, name):
    check(ask, *FAILED[name], 0, 0, 0)


def test_a_failure_does_not_replace_or_outlive_good_data(ask):
    assert headers(ask(Reply({}, 503))) == NO_STORE
    good = ask()
    assert headers(good) == CACHEABLE and good.json()["meta"]["status"] == ""
    assert ask(Reply({}, 503)).json() == good.json()       # from memory
    assert headers(ask(Reply({}, 503), date="2026-12-30")) == NO_STORE


def test_the_times_of_a_normal_reply(ask):
    day = check(ask, usno(), "", 2, 2, 3)
    assert day["sun"] == [{"phen": "Rise", "time": "2026-12-29T06:28:00+08:00"},
                          {"phen": "Set", "time": "2026-12-29T17:11:00+08:00"}]
    assert day["moon"][1] == {"phen": "Rise", "time": "2026-12-29T22:47:00+08:00"}
    assert day["moonphase"] == {"closestphase": {"time": "2026-12-31T02:59:00+08:00", "phase": "Last Quarter"},
                                "curphase": "Waning Gibbous", "fracillum": "67%"}
