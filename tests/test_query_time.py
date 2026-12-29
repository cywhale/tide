"""Times in /api/tide queries (v0.3.6): what they mean, how long a series is,
the moment that is predicted, and which replies may be cached.

Expected values come from integer arithmetic on UTC datetimes, from whole-hour
predictions (their time conversion did not change), or from figures checked
independently, never from the functions under test.
"""
import itertools
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from timescale.time import convert_calendar_dates

from src.model_utils import get_tide_time, parse_query_time, query_span
from test_api_golden_rollback import _build_stores

ROOT = Path(__file__).resolve().parents[1]
STORES = {name: ROOT / "data" / f"{name}.zarr" for name in ("tpxo10", "tpxo9")}
UTC = timezone.utc
NOW = datetime(2026, 12, 29, 17, 30, 0, 123456)
DAY_US = 86400 * 10**6
NO_STORE = ("no-store", "0")


def days(moment):
    """Oracle: days since 1992-01-01 from integer microseconds; naive is UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return (moment - datetime(1992, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1) / DAY_US


def parsed(text):
    """isoformat, or 400."""
    try:
        return parse_query_time(text, NOW)[0].isoformat()
    except (ValueError, OverflowError):
        return 400


def headers(reply):
    return reply.headers.get("cache-control"), reply.headers.get("x-accel-expires")


# ---------- the predicted moment ----------

def test_days_count_offsets_minutes_and_microseconds():
    # Before 1901-02 and after 2100-02 convert_calendar_dates() is a day off in
    # some months (known limit, see change_log.md).
    rng = np.random.default_rng(36)
    first, last = datetime(1901, 2, 2), datetime(2100, 2, 27)
    moments = [first + timedelta(microseconds=int(us)) for us in rng.integers(0, (last - first).days * DAY_US, 3000)]
    moments += [datetime(2028, 2, 29, 23, 59, 59, 999999), datetime(2026, 12, 31, 23, 59, 59), first]
    zones = [None] + [timezone(timedelta(minutes=m)) for m in (0, 480, -300, 330, 345, 765, 840, -720, -210)]
    for k, moment in enumerate(moments):
        moment = moment.replace(tzinfo=zones[k % len(zones)])
        got, labels = get_tide_time(moment, moment)
        assert labels == [moment] and abs(got[0] - days(moment)) < 1e-9, moment


def test_whole_hours_are_bit_identical_to_v035():
    start = datetime(2027, 12, 31)
    got, labels = get_tide_time(start, start + timedelta(days=30))
    assert len(got) == 721 and labels[0] == start and labels[-1] == start + timedelta(days=30)
    assert [float(d) for d in got] == [convert_calendar_dates(t.year, t.month, t.day, t.hour) for t in labels]


# ---------- parsing ----------

@pytest.mark.parametrize("text, expected", [
    ("2026-12-29", "2026-12-29T00:00:00"),
    ("2026-12-29T06:10", "2026-12-29T06:10:00"), ("2026-12-29 06:10:30.25", "2026-12-29T06:10:30.250000"),
    ("2026-12-29T06:10:00Z", "2026-12-29T06:10:00+00:00"), ("2026-12-29T06:10:00.000Z", "2026-12-29T06:10:00+00:00"),
    ("2026-12-29T14:10:00+08:00", "2026-12-29T14:10:00+08:00"), ("2026-12-29T14+08", "2026-12-29T14:00:00+08:00"),
    ("2026-12-29 14-0500", "2026-12-29T14:00:00-05:00"), ("2026-12-29T01:10-05:45", "2026-12-29T01:10:00-05:45"),
    ("2026-12-29T14:10+23:59", "2026-12-29T14:10:00+23:59"),
    # a lost "+"
    ("2026-12-29T14:10 08:00", "2026-12-29T14:10:00+08:00"), ("2026-12-29 14:10:00 05:45", "2026-12-29T14:10:00+05:45"),
    ("2026-12-29T14:10:00.5 08:00", "2026-12-29T14:10:00.500000+08:00"),
])
def test_fixed_moments(text, expected):
    value, fixed = parse_query_time(text, NOW)
    assert (value.isoformat(), fixed) == (expected, True)


@pytest.mark.filterwarnings("ignore:Parsing dates")
@pytest.mark.parametrize("text, expected", [
    ("now", NOW.isoformat()), ("today", NOW.isoformat()),
    ("12:00", "2026-12-29T12:00:00"), ("2:10 PM", "2026-12-29T14:10:00"), ("12:00+08:00", "2026-12-29T12:00:00+08:00"),
    ("12:00 2026-12-28", "2026-12-28T12:00:00"), ("20261229", "2026-12-29T00:00:00"), ("2026-12", "2026-12-01T00:00:00"),
    ("20261229T141000+0800", "2026-12-29T14:10:00+08:00"), ("2026-12-29T14:10+8", "2026-12-29T14:10:00+08:00"),
    ("2026-12-29 14:10+8:00", "2026-12-29T14:10:00+08:00"), ("2026-12-29T14:10 +08:00", "2026-12-29T14:10:00+08:00"),
    ("29 Dec 2026 14:10 UTC", "2026-12-29T14:10:00+00:00"), ("29-12-2026 14:10-03:30", "2026-12-29T14:10:00-03:30"),
    # a "-" of the date is no offset
    ("2026-12-29-14:10", "2026-12-29T14:10:00"), ("2026-12-29-14:10 -08:00", "2026-12-29T14:10:00-08:00"),
    ("14:10-08:00 29-12-2026", "2026-12-29T14:10:00-08:00"), ("2 PM-05:00 12-29-2026", "2026-12-29T14:00:00-05:00"),
])
def test_other_times_are_read_but_not_taken_for_fixed(text, expected):
    value, fixed = parse_query_time(text, NOW)
    assert (value.isoformat(), fixed) == (expected, False)


REJECTED = [
    # not a time
    "", " ", "abc", "NaT", "nan", "2026-02-29", "2026-13-01", "2026-12-29T24:00", "2026-12-29T14:60", "25:00",
    # illegal offsets (F7): no carry, whatever the form of the time
    *("2026-12-29" + sep + clock + offset for sep in "T " for clock in ("14", "14:10", "14:10:00", "14:10:00.5")
      for offset in ("+08:60", "+0865", "-05:99", "-0599", "-11:60", "+24:00", "-24", "+99", "+08:0", "+08:00:30")),
    "2 PM+08:60 2026-12-29", "14:10-11:60 2026-12-29", "29 Dec 2026 14+0860", "20261229T141000+0860", "12:00+08:60",
    # a lost "+" is only restored in one form
    "2026-12-29T14:10 08", "2026-12-29T14:10 0800", "2026-12-29T14:10 08:60", "2026-12-29T14:10 24:00",
    "2026-12-29T14 08:00", "2026-12-29 14 08:00", "12:00 08:00", "2026-12-29T14:10 8:00",
    # ambiguous zones (D3), in any case and position
    *(f"2026-12-29 14:10{zone}" for zone in (
        " CST", " EST", " cst", " Est", " PDT", " XYZ", " UTC+8", " UTC+08", " utc+8", " GMT+8", " GMT+0800",
        " GMT+08:00", " GMT-05:00", " UTC -5", "Z+8", "Z+08:00", " Z+8", " BST+01:00", " +0800 (CST)", " +08:00 UTC")),
    "CST 2026-12-29 14:10", "2026-12-29 2:10 PM EST", "2:10 PM CST 2026-12-29", "12:00 CST",
    "Tue Dec 29 2026 14:10:00 GMT+0800", "Tue Dec 29 2026 14:10:00 GMT+0800 (Taipei Standard Time)",
    # more than one offset (F12), also if they are equal or the first one is illegal
    *("2026-12-29" + sep + clock + first + gap + second for sep in "T " for clock in ("14", "14:10:00", "14:10:00.5")
      for first, second in (("+09:00", "+08:00"), ("+08:00", "-05:00"), ("-05:00", "+08:00"), ("-05:00", "-05:00"),
                            ("+08:00", "+08:00"), ("+08:60", "+08:00"), ("+0900", "+0800"), ("-0599", "+08"), ("+08", "+08"))
      for gap in ("", " ")),
    "2026-12-29T14:10:00 09:00+08:00", "2026-12-29T14:10:00+09:00 08:00", "14:10+09:00+08:00 2026-12-29",
    "29 Dec 2026 14:10-05:00+08:00", "20261229T141000+0900+0800", "2 PM+09:00+08:00 2026-12-29",
    "2026-12-29-09:00 14:10+08:00", "2026-12-29-0900 14:10+08:00", "29-12-2026-09 14:10+08:00", "20261229-09 14:10+08:00",
    "2026-12-29-09:00 2 PM+08:00", "-09:00 29 Dec 2026 14:10+08:00", "2026-12-29T14:10:00Z+08:00", "2026-12-29T14:10:00+08:00Z",
    # outside 1677-2262 (F8), also when only the UTC time or only the local time is
    "2500-01-01", "12:00 2500-01-01", "12:00 0001-01-01", "12:00 9999-12-31", "12:00 10000-01-01", "12:00 " + "9" * 400,
    "2262-04-11T23:47:17", "2262-04-11T23:47:16-08:00", "23:00-08:00 2262-04-11", "02:00+08:00 2262-04-12",
    "1677-09-21T00:12:43", "1677-09-21T00:13+08:00", "00:13+08:00 1677-09-21", "20:00-05:00 1677-09-20",
]


@pytest.mark.parametrize("text", REJECTED)
def test_rejected(text):
    assert parsed(text) == 400


@pytest.mark.filterwarnings("ignore:Parsing dates")
def test_date_clock_and_offset_combinations():
    """Every legal offset is applied as written; every illegal one is refused."""
    dates = ["2026-12-29", "20261229", "2026/12/29", "29 Dec 2026", "December 29th 2026", "29-12-2026", "Tue Dec 29 2026"]
    clocks = {"14:10": (14, 10, 0), "14:10:30": (14, 10, 30), "14": (14, 0, 0), "2:10 PM": (14, 10, 0), "2 PM": (14, 0, 0)}
    hours_minutes = [(0, 0), (5, 30), (5, 45), (8, 0), (12, 45), (14, 0), (23, 59), (20, 26), (12, 29),
                     (5, 99), (8, 60), (8, 65), (11, 60), (19, 86), (24, 0), (99, 0)]
    accepted = 0
    for date, clock, space, sign, colon, (h, m) in itertools.product(
            dates, clocks, ("", " "), "+-", (":", ""), hours_minutes):
        text = f"{date} {clock}{space}{sign}{h:02d}{colon}{m:02d}"
        if h > 23 or m > 59:
            assert parsed(text) == 400, text
            continue
        try:
            value, fixed = parse_query_time(text, NOW)
        except ValueError:
            with pytest.raises(ValueError):     # pandas alone cannot read it either
                pd.to_datetime(text)
            continue
        offset = timedelta(hours=h, minutes=m) * (1 if sign == "+" else -1)
        assert value.utcoffset() == offset and value.tz_localize(None) == datetime(2026, 12, 29, *clocks[clock]), text
        assert not fixed or (date == "2026-12-29" and not space)
        accepted += 1
    assert accepted > 2000


def test_the_bounds_of_the_nanosecond_range_still_work():
    for text in ("2262-04-11T23:47:16.854775807", "1677-09-21T00:12:44", "2262-04-11T23:47:16Z",
                 "2262-04-11T15:00-08:00", "1677-09-21T09:00+08:00", "10:00 1677-09-21"):
        value = parse_query_time(text, NOW)[0]
        assert get_tide_time(value, value)[1] == [value]


# ---------- the span ----------

A = "2026-12-15T06:10:00Z"
SPANS = [   # start, end, number of times, first label
    (A, A, 1, None), (A, "2026-12-15T07:09:59Z", 1, None), (A, "2026-12-15T07:10:00Z", 2, None),
    (A, "2027-01-14T06:10:00Z", 721, None), (A, "2027-01-14T06:10:01Z", 721, None),
    (A, "2027-01-15T05:10:00Z", 721, None), (A, "2027-01-15T06:10:00Z", 721, None),
    ("2027-01-14T06:10:00Z", A, 721, "2026-12-15T06:10:00+00:00"),
    ("2027-12-15T06:10:00Z", A, 721, "2026-12-15T06:10:00+00:00"),
    ("2026-12-15T14:10:00+08:00", A, 1, "2026-12-15T14:10:00+08:00"),
    ("2026-12-15T06:10:00", "2026-12-15T01:10:00-05:00", 1, "2026-12-15T06:10:00"),
    ("2026-12-15T06:10:00", "2026-12-15T16:10:00+08:00", 3, "2026-12-15T06:10:00"),
    ("2027-02-14T01:10:00-05:00", "2026-12-15T14:10:00+08:00", 721, "2026-12-15T14:10:00+08:00"),
    ("2028-02-28T23:30", "2028-03-01T00:30", 26, None), ("2027-02-28T23:30", "2027-03-01T00:30", 2, None),
    ("2028-02-10", "2028-03-11", 721, None), ("2026-12-31T23:30:30", "2027-01-01T00:30:30", 2, None),
    ("1677-09-21T00:12:44", "2262-04-11T23:47:16", 721, None),
    ("2262-04-11T23:47:16", "1677-09-21T00:12:44", 721, "1677-09-21T00:12:44"),
    ("2262-04-11T23:47:16.854775807", None, 1, None), ("2262-04-11T22:00", "2262-04-11T23:30", 2, None),
]


@pytest.mark.parametrize("start, end, count, first", SPANS)
def test_series_length_and_labels(client, start, end, count, first):
    reply = client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, "start": start, **({"end": end} if end else {})})
    assert reply.status_code == 200
    body = reply.json()
    assert len(body["time"]) == len(body["z"]) == count
    assert body["time"][0] == (first or pd.Timestamp(start).isoformat())
    if count > 1:
        labels = [datetime.fromisoformat(t) for t in body["time"]]
        assert {b - a for a, b in zip(labels, labels[1:])} == {timedelta(hours=1)}


def test_the_limit_applies_before_any_series_is_built():
    start, end = pd.Timestamp("1677-09-21T00:12:44"), pd.Timestamp("2262-04-11T23:47:16")
    for pair in ((start, end), (end, start)):
        assert query_span(*pair, timedelta(days=30)) == (start, start + timedelta(days=30))


@pytest.mark.parametrize("bad", ["12:00 2500-01-01", "12:00 0001-01-01", "2026-12-29T14:10:00+09:00+08:00", "2026-12-29T14:10:00.5+08:60+08:00", "2026-12-29 14+08:60", "2026-12-29 CST", ""])
def test_errors_name_the_parameter(client, bad):
    good = "2026-12-29"
    for params, name in (({"start": bad}, "start"), ({"start": good, "end": bad}, "end"), ({"end": bad}, "end"),
                         ({"start": bad, "end": bad}, "start")):
        reply = client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, **params})
        assert (reply.status_code, reply.json()) == (400, {"detail": f"Invalid {name} datetime format"})
        assert headers(reply) == (None, None)


@pytest.mark.parametrize("late", ["2262-04-11T23:00Z", "2262-04-11T23:00", "2262-04-11T18:00-05:00"])
def test_a_later_time_that_the_first_offset_cannot_express(client, late):
    early = "2262-04-11T22:00+08:00"
    for start, end, name in ((early, late, "end"), (late, early, "start")):
        reply = client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, "start": start, "end": end})
        assert (reply.status_code, reply.json()) == (400, {"detail": f"Invalid {name} datetime format"})


def test_naive_and_aware_times_near_the_bounds(client):
    for start, end, first, count in (
            ("2262-04-11T22:00", "2262-04-11T23:00Z", "2262-04-11T22:00:00", 2),
            ("2262-04-11T23:00Z", "2262-04-11T22:00", "2262-04-11T22:00:00", 2),
            ("2262-04-11T17:00-05:00", "2262-04-11T23:00", "2262-04-11T17:00:00-05:00", 2),
            ("2262-04-11T22:00+08:00", "2262-04-11T15:00", "2262-04-11T22:00:00+08:00", 2),
            ("1677-09-21T09:00+08:00", "1677-09-21T02:00", "1677-09-21T09:00:00+08:00", 2),
            ("1677-09-21T01:00", "1677-09-21T10:00+08:00", "1677-09-21T01:00:00", 2),
            ("2262-04-11T23:00", "1677-09-21T09:00+08:00", "1677-09-21T09:00:00+08:00", 721)):
        reply = client.get("/api/tide", params={"lon0": 120.1, "lat0": 10.1, "start": start, "end": end})
        assert reply.status_code == 200, (start, end)
        assert (reply.json()["time"][0], len(reply.json()["time"])) == (first, count)


# ---------- the API on a synthetic store ----------

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    import tide_app
    store = _build_stores(tmp_path_factory.mktemp("times"))[1]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(store))
        with TestClient(tide_app.app, raise_server_exceptions=False) as c:
            yield c


@pytest.fixture
def clock(monkeypatch):
    """The app's current time is NOW; counts how often it is read."""
    import tide_app
    reads = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            reads.append(tz)
            return NOW.replace(tzinfo=UTC)
    monkeypatch.setattr(tide_app, "datetime", Clock)
    return reads


POINT = {"lon0": 120.1, "lat0": 10.1}
INVALID_POINT = {"lon0": 120.1, "lat0": 10 + 2 / 30}
BBOX = {"lon0": 120, "lon1": 120.2, "lat0": 10, "lat1": 10.2, "sample": 1}
FIXED = "2026-12-29T06:10:00.000Z"


@pytest.mark.parametrize("where", [POINT, INVALID_POINT, BBOX])
@pytest.mark.parametrize("times, cacheable, first", [
    ({"start": FIXED}, True, "2026-12-29T06:10:00+00:00"),
    ({"start": FIXED, "end": "2026-12-29T14:30+08:00"}, True, "2026-12-29T06:10:00+00:00"),
    ({"start": "2026-12-29T14:10 08:00"}, True, "2026-12-29T14:10:00+08:00"),
    ({}, False, NOW.isoformat()),
    ({"start": "now"}, False, NOW.isoformat()),
    ({"start": "today"}, False, NOW.isoformat()),
    ({"start": "12:00"}, False, "2026-12-29T12:00:00"),
    ({"start": FIXED, "end": "now"}, False, "2026-12-29T06:10:00+00:00"),
    ({"end": FIXED}, False, "2026-12-29T06:10:00+00:00"),
    ({"start": "20261229"}, False, "2026-12-29T00:00:00"),
])
def test_only_fixed_times_may_be_cached(client, clock, where, times, cacheable, first):
    reply = client.get("/api/tide", params={**where, **times})
    assert reply.status_code == 200 and len(clock) == 1
    assert headers(reply) == ((None, None) if cacheable else NO_STORE)
    if where is INVALID_POINT:
        assert reply.json() == {}
    else:
        assert reply.json()["time"][0] == first


def test_const_and_errors_keep_their_headers(client):
    for path, params, status in (("/api/tide/const", {"lon": "120.1", "lat": "10.1"}, 200),
                                 ("/api/tide", {"lon0": 500, "lat0": 0}, 400)):
        reply = client.get(path, params=params)
        assert reply.status_code == status and headers(reply) == (None, None)


def test_a_bbox_computes_only_the_earlier_moment(client, monkeypatch):
    import tide_app
    asked, real = [], tide_app.get_tide_time
    monkeypatch.setattr(tide_app, "get_tide_time", lambda *a: asked.append(a) or real(*a))
    reply = client.get("/api/tide", params={**BBOX, "start": "2027-12-15T06:10Z", "end": "2026-12-15T14:10+08:00"})
    assert reply.json()["time"] == ["2026-12-15T14:10:00+08:00"]
    [(first, last)] = asked
    assert first == last


CHILD = """
import json, sys
from datetime import datetime, timezone
import pandas as pd
sys.path.insert(0, ".")
import tide_app
from src.model_utils import get_tide_time, parse_query_time
now = datetime(2026, 12, 29, 17, 30)        # already the 30th in Taipei
def read(text):
    try:
        value = parse_query_time(text, now)[0]
    except ValueError:
        return 400
    return value.isoformat(), get_tide_time(value, value)[0][0].hex()
start, _, cacheable = tide_app.query_times(None, None)
late = abs((datetime.now(timezone.utc).replace(tzinfo=None) - start).total_seconds())
print(json.dumps([[read(t) for t in json.loads(sys.argv[1])], late < 60, cacheable]))
"""


def test_the_host_time_zone_does_not_matter():
    import json
    texts = ["now", "today", "12:00", "12:00+08:00", "2026-12-29", "2026-12-29T06:10", "2026-12-29T14:10+08:00",
             "2026-12-29 2:10 PM CST", "12:00 EST", "10:00 Dec 29", "10:00 29"]
    runs = [subprocess.Popen([sys.executable, "-c", CHILD, json.dumps(texts)], cwd=ROOT, stdout=subprocess.PIPE,
                             text=True, env={**os.environ, "TZ": tz, "PYTHONDONTWRITEBYTECODE": "1"})
            for tz in ("UTC", "Asia/Taipei", "America/Chicago")]
    replies = [json.loads(run.communicate(timeout=120)[0]) for run in runs]
    assert replies[0] == replies[1] == replies[2] and replies[0][1:] == [True, False]
    assert [r if r == 400 else r[0] for r in replies[0][0]] == [
        "2026-12-29T17:30:00", "2026-12-29T17:30:00", "2026-12-29T12:00:00", "2026-12-29T12:00:00+08:00",
        "2026-12-29T00:00:00", "2026-12-29T06:10:00", "2026-12-29T14:10:00+08:00", 400, 400,
        "2026-12-29T10:00:00", "2026-12-29T10:00:00"]


# ---------- real stores ----------

@pytest.fixture(scope="module", params=STORES)
def real(request):
    from fastapi.testclient import TestClient

    import tide_app
    if not STORES[request.param].exists():
        pytest.skip(f"{request.param} store absent")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(STORES[request.param]))
        with TestClient(tide_app.app) as c:
            c.store = request.param
            yield c


def series(client, start, end=None, **params):
    params = {"lon0": 123.124, "lat0": 23.241, "append": "z,u,v", "start": start, **({"end": end} if end else {}), **params}
    reply = client.get("/api/tide", params=params)
    assert reply.status_code == 200
    return reply.json()


# z at 123.124, 23.241 on 2026-12-29. TPXO10: checked independently by Codex.
REFERENCE = {
    "tpxo10": {"06:00:00": -13.351895, "06:10:00": -16.415409, "06:10:30": -16.563555, "06:50:00": -26.462659,
               "07:00:00": -28.325034},
    "tpxo9": {"06:00:00": -12.509352, "06:10:00": -15.702288}}


def test_reference_values(real):
    for clock, z in REFERENCE[real.store].items():
        assert series(real, f"2026-12-29T{clock}Z")["z"][0] == pytest.approx(z, abs=1e-6), clock


def test_minutes_match_the_interpolated_whole_hours(real):
    """24 whole hours around the moment, as a polynomial: no time conversion of
    anything but whole hours is involved."""
    from scipy.interpolate import BarycentricInterpolator
    hours = np.arange(-11, 13)
    for lon, lat in ((123.124, 23.241), (-157.86453, 21.303333), (-30, 0.02), (179.99, -30)):
        around = series(real, "2026-12-28T19:00Z", "2026-12-29T18:00Z", lon0=lon, lat0=lat)
        for minute, second in ((10, 0), (30, 0), (50, 30)):
            got = series(real, f"2026-12-29T06:{minute}:{second:02d}Z", lon0=lon, lat0=lat)
            for name in "zuv":
                want = BarycentricInterpolator(hours, around[name])((minute * 60 + second) / 3600)
                assert got[name][0] == pytest.approx(float(want), abs=1e-5), (lon, lat, minute, name)


def test_equivalent_times_give_equal_values(real):
    values = [[series(real, start)[name][0] for name in "zuv"] for start in (
        "2026-12-29T06:10", "2026-12-29T06:10:00.000Z", "2026-12-29T14:10+08:00", "2026-12-29T01:10-05:00",
        "2026-12-29T11:55+05:45", "2026-12-29T14:10 08:00")]
    assert all(v == values[0] for v in values)


def test_the_bbox_agrees_with_a_point(real):
    start = "2026-12-29T14:10+08:00"
    box = real.get("/api/tide", params={"lon0": 123, "lon1": 123.2, "lat0": 23, "lat1": 23.2, "sample": 1,
                                        "append": "z,u,v", "start": start}).json()
    k = len(box["z"]) // 2
    point = series(real, start, lon0=box["longitude"][k], lat0=box["latitude"][k])
    for name in "zuv":
        assert box[name][k] == pytest.approx(point[name][0], abs=1e-5)


def test_the_hidy_request(real):
    url = ("/api/tide?lon0=123.124&lat0=23.241&start=2026-12-29T06:10:00.000Z&end=2027-01-01T06:10:00.000Z"
           "&append=z,u,v&mode=truncate")
    reply = real.get(url)
    body = reply.json()
    assert reply.status_code == 200 and headers(reply) == (None, None)
    start = datetime(2026, 12, 29, 6, 10, tzinfo=UTC)
    assert body["time"] == [(start + timedelta(hours=k)).isoformat() for k in range(73)]
    assert body["time"][0] == "2026-12-29T06:10:00+00:00"
    assert set(body) == {"longitude", "latitude", "time", "z", "u", "v"}
    assert {len(body[name]) for name in "zuv"} == {73}
    if real.store == "tpxo10":
        assert body["z"][0] == -16.415
    exact = series(real, "2026-12-30T06:10:00Z")       # a day later, untruncated
    for name in "zuv":
        assert abs(body[name][24] - exact[name][0]) <= 5.01e-4
