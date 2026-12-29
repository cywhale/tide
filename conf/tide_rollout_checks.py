#!/usr/bin/env python3
"""HTTP checks for the v0.3.6 rollout on VM24: see the v0.3.6 section of
dev_tpxo10/DEPLOYMENT_VM24.md. Only GET requests, sent to this host with TLS
verification on.

    tide_rollout_checks.py time PORT       PORT serves v0.3.6; no cached reply counts
    tide_rollout_checks.py prime           store replies of v0.3.5 in nginx's cache
    tide_rollout_checks.py cache           after the purge, users get v0.3.6 on 443
    tide_rollout_checks.py recovered PORT  as `time`, for v0.3.5
    tide_rollout_checks.py recovered-cache as `cache`, for v0.3.5

Exit 0 and a last line "OK ..." only if every check passed. Python 3.11, curl.
"""
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

HOST = "eco.odb.ntu.edu.tw"
PROXY = 443                             # nginx; any other port is the app itself
POINT = {"lon0": 123.124, "lat0": 23.241, "mode": "truncate"}
CONST = {"lon": 123.124, "lat": 23.241, "constituent": "m2", "mode": "object"}
FORECAST = {"lon": 123.442, "lat": 25.086}
AT_0610 = "2026-12-29T06:10:00.000Z"

# Known answers, none of them from the replies under test. TPXO10, cm.
Z_0610, Z_0600 = -16.415, -13.352       # v0.3.5 gives the second for 06:10, too
# 2026-12-29 at FORECAST in +05:45, from a series with one value per minute.
EVENTS = [("LOW", "01:58", -74.96), ("HIGH", "08:37", 47.42), ("LOW", "14:21", -26.49), ("HIGH", "20:11", 44.92)]
# v0.3.5 put the same events 14 to 16 minutes later.
OLD_EVENTS = [("LOW", "02:13", -74.96), ("HIGH", "08:53", 47.39), ("LOW", "14:36", -26.44), ("HIGH", "20:26", 44.81)]
EVENT_MINUTES, EVENT_CM = 5, 0.5
CLOCK_SLACK = timedelta(seconds=2)


class Failed(Exception):
    pass


def need(condition, message):
    if not condition:
        raise Failed(message)


class Reply:
    def __init__(self, port, path, query, status=200):
        # The usual spelling of a URL: ":" and "," as they are, "+" as %2B.
        self.name = f"{path}?{urlencode(query, safe=':,')}"
        command = ["curl", "-q", "-sSi", "--http1.1", "--noproxy", "*", "--max-time", "60",
                   "--resolve", f"{HOST}:{port}:127.0.0.1", f"https://{HOST}:{port}{self.name}"]
        self.sent = datetime.now(timezone.utc)
        run = subprocess.run(command, capture_output=True)
        self.received = datetime.now(timezone.utc)
        need(run.returncode == 0, f"curl: {run.stderr.decode(errors='replace').strip()}")
        head, _, body = run.stdout.partition(b"\r\n\r\n")
        first, *lines = head.decode("latin-1").split("\r\n")
        found = first.split()[1:2]
        self.need(found == [str(status)], f"HTTP {' '.join(found)}, expected {status}")
        self.headers = {}
        for line in lines:
            name, _, value = line.partition(":")
            self.headers.setdefault(name.strip().lower(), []).append(value.strip())
        self.cache = ",".join(self.headers.get("x-api-cache", []))
        try:
            self.body = json.loads(body, parse_constant=float)
        except ValueError:
            raise Failed(f"{self.name}: not JSON") from None
        self.need(isinstance(self.body, dict), "not a JSON object")

    def need(self, condition, message):
        need(condition, f"{self.name}: {message}")

    def need_cache(self, *states):
        self.need(self.cache in states, f"cache {self.cache or 'unknown'}, expected {' or '.join(states)}")

    @property
    def no_store(self):
        values = ",".join(self.headers.get("cache-control", [])).lower().split(",")
        return "no-store" in [value.strip() for value in values]

    def need_no_store(self, port):
        self.need(self.no_store, "no Cache-Control: no-store")
        if port != PROXY:               # nginx obeys and removes this one
            self.need(self.headers.get("x-accel-expires") == ["0"], "no X-Accel-Expires: 0")

    def number(self, value, what, limit=1000):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        self.need(ok and abs(value) < limit, f"{what} is not a plausible number: {value!r}")
        return value

    def moment(self, text, what):
        try:
            return datetime.fromisoformat(text)
        except (TypeError, ValueError):
            raise Failed(f"{self.name}: {what} is not a time: {text!r}") from None

    def tide(self):
        """(time as written, z) of a reply with one moment."""
        values = {}
        for name in ("time", "z", "longitude", "latitude"):
            value = self.body.get(name)
            self.need(isinstance(value, list) and len(value) == 1, f"{name} is not a list of one value")
            values[name] = value[0]
        for name, given in (("longitude", POINT["lon0"]), ("latitude", POINT["lat0"])):
            self.need(abs(self.number(values[name], name) - given) < 0.02, f"wrong {name}: {values[name]}")
        self.moment(values["time"], "time")
        return values["time"], self.number(values["z"], "z")

    def need_z(self, expected):
        z = self.tide()[1]
        self.need(abs(z - expected) < 0.0005, f"z = {z}, expected {expected}")

    def forecast(self):
        """(local date, tide events as (kind, time, height), USNO's status)."""
        try:
            status, [day] = self.body["meta"]["status"], self.body["days"]
            date, rows = day["local_date"], [(row["phen"], row["time"], row["height"]) for row in day["tide"]]
            sun_and_moon = day["sun"], day["moon"]
        except (KeyError, TypeError, ValueError):
            raise Failed(f"{self.name}: a field is missing or malformed") from None
        date = self.moment(date, "local_date")
        self.need(len(rows) >= 2, f"{len(rows)} tide events")
        events = [(kind, self.moment(at, "event time"), self.number(height, "height")) for kind, at, height in rows]
        for kind, at, _ in events:
            self.need(kind in ("HIGH", "LOW"), f"unknown event {kind!r}")
            self.need(at.utcoffset() == date.utcoffset() and at.date() == date.date(), f"event on another day: {at}")
        for (kind, at, height), (next_kind, next_at, next_height) in zip(events, events[1:]):
            self.need(at < next_at and kind != next_kind and (height > next_height) == (kind == "HIGH"),
                      "the events are not alternating HIGH and LOW in time order")
        # Missing sun/moon data is no failure of the tide, but must be said and not be kept.
        self.need(isinstance(status, str) and (not status or status.startswith("USNO status: ")),
                  f"unknown meta.status {status!r}")
        self.need(status or all(isinstance(value, list) and value for value in sun_and_moon),
                  "sun or moon data is missing without a meta.status")
        if status:
            print(f"NOTE: {status} (the tide is checked all the same)")
        return date, events, status

    def need_events(self, expected):
        _, events, status = self.forecast()
        text = ", ".join(f"{kind} {at:%H:%M} {height}" for kind, at, height in events)
        ok = len(events) == len(expected) and all(
            kind == want and abs(at - datetime.fromisoformat(f"2026-12-29T{clock}:00+05:45"))
            <= timedelta(minutes=EVENT_MINUTES) and abs(height - cm) <= EVENT_CM
            for (kind, at, height), (want, clock, cm) in zip(events, expected))
        self.need(ok, f"wrong tide events: {text}")
        return status


def fixed_tide(port, **more):
    return Reply(port, "/api/tide", {**POINT, "start": AT_0610, **more})


def fraction_forecast(port, **more):
    return Reply(port, "/api/tide/forecast", {**FORECAST, "date": "2026-12-29", "tz": "+05:45", **more})


def check_current_tide(port, more):
    """Two replies about now: the label is now, it advances, and z belongs to it."""
    labels = []
    for _ in range(2):
        reply = Reply(port, "/api/tide", {**POINT, **more})
        reply.need_no_store(port)
        if port == PROXY:
            reply.need_cache("MISS")
        label, z = reply.tide()
        at = reply.moment(label, "time")
        reply.need(at.tzinfo is None, f"{label} has an offset")
        at = at.replace(tzinfo=timezone.utc)
        reply.need(reply.sent - CLOCK_SLACK <= at <= reply.received + CLOCK_SLACK,
                   f"{label} is not the current time, {reply.received:%Y-%m-%dT%H:%M:%S} UTC")
        same = Reply(port, "/api/tide", {**POINT, "start": label, **more})
        same_label, same_z = same.tide()
        same.need(same_label == label, f"the time is {same_label}")
        reply.need(abs(same_z - z) < 0.0015, f"z = {z}, but {same_z} when asked for {label}")
        labels.append(at)
        time.sleep(1)
    need(labels[1] > labels[0], f"the current time does not advance: {labels[0]}, then {labels[1]}")


def check_current_forecast(port, more):
    for _ in range(2):
        reply = Reply(port, "/api/tide/forecast", {**FORECAST, **more})
        reply.need_no_store(port)
        if port == PROXY:
            reply.need_cache("MISS")
        date, _, _ = reply.forecast()
        reply.need(date.utcoffset() == timedelta(0) and date.date() in (reply.sent.date(), reply.received.date()),
                   f"local_date is {date}")


def check_fraction_forecast(port, more, expected=EVENTS):
    """Returns whether the reply was complete, that is, may be cached."""
    reply = fraction_forecast(port, **more)
    status = reply.need_events(expected)
    if expected is EVENTS:
        reply.need(reply.no_store == bool(status), f"no-store is {reply.no_store} with meta.status {status!r}")
        if status and port == PROXY:
            reply.need_cache("MISS")
    return not status, reply


def check_time(port):
    more = {"check": time.time_ns()}    # makes every URL new, so that no cached reply answers
    fixed_tide(port, **more).need_z(Z_0610)
    fixed_tide(port, **{"start": "2026-12-29T14:10:00+08:00", **more}).need_z(Z_0610)
    fixed_tide(port, **{"start": "2026-12-29T06:00:00Z", **more}).need_z(Z_0600)
    for path, query, detail in (
            ("/api/tide", {**POINT, "start": "2026-12-29 14+08:60"}, "Invalid start datetime format"),
            ("/api/tide", {**POINT, "start": "2026-12-29T14:10:00+09:00+08:00"}, "Invalid start datetime format"),
            ("/api/tide/forecast", {**FORECAST, "date": "2026-12-29", "tz": "+14:01"}, "Invalid tz"),
            ("/api/tide/forecast", {**FORECAST, "date": "2026-12-29", "tz": "+0010"}, "Invalid tz")):
        reply = Reply(port, path, {**query, **more}, status=400)
        reply.need(str(reply.body.get("detail")).startswith(detail), f"unexpected error {reply.body}")
    check_fraction_forecast(port, more)
    check_current_tide(port, more)
    check_current_forecast(port, more)
    return f"port {port} serves v0.3.6"


def check_const(*states):
    reply = Reply(PROXY, "/api/tide/const", CONST)
    for name in ("grid_lon", "z_m2_amp", "z_m2_ph"):
        value = reply.body.get(name)
        reply.need(isinstance(value, list) and len(value) == 1, f"{name} is not a list of one value")
        reply.number(value[0], name)
    if states:
        reply.need_cache(*states)


def check_prime():
    for states in ((), ("HIT",)):       # the second reply shows that the first was stored
        tide, forecast = fixed_tide(PROXY), fraction_forecast(PROXY)
        tide.need_z(Z_0600)
        forecast.need_events(OLD_EVENTS)
        if states:
            tide.need_cache(*states)
            forecast.need_cache(*states)
        check_const(*states)
    return "replies of v0.3.5 are in the cache"


def check_cache():
    """STALE and UPDATING are old replies as much as HIT, so what counts is the
    content; the cache status is checked in addition."""
    for states in (("MISS", "HIT"), ("HIT",)):
        reply = fixed_tide(PROXY)
        reply.need_z(Z_0610)
        reply.need_cache(*states)
    stored, _ = check_fraction_forecast(PROXY, {})
    again, reply = check_fraction_forecast(PROXY, {})
    if stored:
        reply.need(again, "a complete reply was not kept")
        reply.need_cache("HIT")
    check_current_tide(PROXY, {})
    check_current_forecast(PROXY, {})
    check_const("HIT")                  # anything else: was it purged?
    return "443 serves v0.3.6, also from the cache"


def check_recovered(port, more=None):
    more = {"check": time.time_ns()} if more is None else more
    fixed_tide(port, **more).need_z(Z_0600)
    check_fraction_forecast(port, more, OLD_EVENTS)
    return f"port {port} serves v0.3.5"


def check_recovered_cache():
    for _ in range(2):
        check_recovered(PROXY, {})
    check_const("HIT")
    return "443 serves v0.3.5, also from the cache"


def main(args):
    checks = {"prime": check_prime, "cache": check_cache, "recovered-cache": check_recovered_cache}
    port_checks = {"time": check_time, "recovered": check_recovered}
    if len(args) == 1 and args[0] in checks:
        name, run = args[0], checks[args[0]]
    elif len(args) == 2 and args[0] in port_checks and args[1].isdecimal():
        name, run = args[0], lambda: port_checks[args[0]](int(args[1]))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        result = run()
    except Failed as exc:
        print(f"FAIL {name}: {exc}", file=sys.stderr)
        return 1
    print(f"OK {name}: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
