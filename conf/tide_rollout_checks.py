#!/usr/bin/env python3
"""HTTP checks for the v0.3.6 rollout on VM24: see the v0.3.6 section of
dev_tpxo10/DEPLOYMENT_VM24.md. Only GET requests, sent to this host with TLS
verification on.

    tide_rollout_checks.py time PORT       PORT serves v0.3.6; no cached reply counts
    tide_rollout_checks.py prime           store replies of v0.3.5 in nginx's cache
    tide_rollout_checks.py cache           after the purge, users get v0.3.6 on 443
    tide_rollout_checks.py recovered PORT  as `time`, for v0.3.5
    tide_rollout_checks.py recovered-cache as `cache`, for v0.3.5

Exit 0 and a last line "OK ..." only if every check passed; 1 and "FAIL ..." if
not. `prime` exits 3 with "RETRY ..." if every reply is right but nginx was just
renewing one: see the runbook for what to do then. Python 3.11, curl.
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

# Known answers, none of them from the replies under test. TPXO10, cm.
Z_0610, Z_0600 = -16.415, -13.352       # v0.3.5 gives the second for 06:10, too, labelled 06:10
# 2026-12-29 at FORECAST in +05:45, from a series with one value per minute.
EVENTS = [("LOW", "01:58", -74.96), ("HIGH", "08:37", 47.42), ("LOW", "14:21", -26.49), ("HIGH", "20:11", 44.92)]
# v0.3.5 put the same events 14 to 16 minutes later.
OLD_EVENTS = [("LOW", "02:13", -74.96), ("HIGH", "08:53", 47.39), ("LOW", "14:36", -26.44), ("HIGH", "20:26", 44.81)]
EVENT_DAY = "2026-12-29T00:00:00+05:45"
EVENT_MINUTES, EVENT_CM = 5, 0.5
CLOCK_SLACK = timedelta(seconds=2)

FIRST, SECOND = ("MISS", "HIT"), ("HIT",)       # cache states of two requests for one URL
RENEWING = ("STALE", "UPDATING", "EXPIRED")     # nginx had an old entry and gets a new one


class Failed(Exception):
    pass


class Renewing(Exception):
    """All is right but the state of the cache, and that will pass."""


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

    def need_tide(self, label, expected):
        """The time as v0.3.5 and v0.3.6 write it, offset included: the same
        moment at another offset is wrong. And its z."""
        found, z = self.tide()
        self.need(found == label, f"the time is {found}, expected {label}")
        self.need(abs(z - expected) < 0.0005, f"z = {z}, expected {expected}")

    def forecast(self):
        """(local date, tide events as (kind, time, height)). All times must have
        the offset that meta.timezone names."""
        try:
            zone, [day] = self.body["meta"]["timezone"], self.body["days"]
            date, rows = day["local_date"], [(row["phen"], row["time"], row["height"]) for row in day["tide"]]
        except (KeyError, TypeError, ValueError):
            raise Failed(f"{self.name}: a field is missing or malformed") from None
        date = self.moment(date, "local_date")
        self.need(date.utcoffset() is not None and f"{date:%H:%M:%S}" == "00:00:00", f"local_date is no midnight: {date}")
        self.need(date.isoformat()[19:] == zone, f"meta.timezone is {zone!r}, but local_date {date}")
        self.need(len(rows) >= 2, f"{len(rows)} tide events")
        events = [(kind, self.moment(at, "event time"), self.number(height, "height")) for kind, at, height in rows]
        for kind, at, _ in events:
            self.need(kind in ("HIGH", "LOW"), f"unknown event {kind!r}")
            self.need(at.utcoffset() == date.utcoffset(), f"event without the offset {zone}: {at}")
            self.need(at.date() == date.date(), f"event on another day: {at}")
        for (kind, at, height), (next_kind, next_at, next_height) in zip(events, events[1:]):
            self.need(at < next_at and kind != next_kind and (height > next_height) == (kind == "HIGH"),
                      "the events are not alternating HIGH and LOW in time order")
        return date, events

    def need_events(self, expected):
        """The forecast of fixed_forecast(): first the day and the offset, then
        the times on the clock there."""
        date, events = self.forecast()
        self.need(date.isoformat() == EVENT_DAY, f"local_date is {date}, expected {EVENT_DAY}")
        text = ", ".join(f"{kind} {at:%H:%M} {height}" for kind, at, height in events)
        ok = len(events) == len(expected) and all(
            kind == want and abs(at - datetime.fromisoformat(f"{EVENT_DAY[:10]}T{clock}:00{EVENT_DAY[19:]}"))
            <= timedelta(minutes=EVENT_MINUTES) and abs(height - cm) <= EVENT_CM
            for (kind, at, height), (want, clock, cm) in zip(events, expected))
        self.need(ok, f"wrong tide events: {text}")

    def complete(self):
        """v0.3.6 only: whether the forecast has its sun and moon data. Without
        them the tide is no less right, but the reply must say so."""
        try:
            status, sun_and_moon = self.body["meta"]["status"], [self.body["days"][0][name] for name in ("sun", "moon")]
        except (KeyError, TypeError, IndexError):
            raise Failed(f"{self.name}: a field is missing or malformed") from None
        self.need(isinstance(status, str) and (not status or status.startswith("USNO status: ")),
                  f"unknown meta.status {status!r}")
        self.need(status or all(isinstance(value, list) and value for value in sun_and_moon),
                  "sun or moon data is missing without a meta.status")
        if status:
            print(f"NOTE: {status} (the tide is checked all the same)")
        return not status


def fixed_tide(port, z, start="2026-12-29T06:10:00.000Z", label="2026-12-29T06:10:00+00:00", **more):
    reply = Reply(port, "/api/tide", {**POINT, "start": start, **more})
    reply.need_tide(label, z)
    return reply


def fixed_forecast(port, events, **more):
    reply = Reply(port, "/api/tide/forecast", {**FORECAST, "date": EVENT_DAY[:10], "tz": EVENT_DAY[19:], **more})
    reply.need_events(events)
    return reply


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
        date, _ = reply.forecast()
        reply.complete()
        reply.need(date.utcoffset() == timedelta(0) and date.date() in (reply.sent.date(), reply.received.date()),
                   f"local_date is {date}")


def new_fixed_forecast(port, more):
    """(reply of v0.3.6, whether it is complete). Only a complete one may be kept."""
    reply = fixed_forecast(port, EVENTS, **more)
    complete = reply.complete()
    if complete:
        reply.need(not reply.no_store and "x-accel-expires" not in reply.headers, "a complete reply must not be no-store")
    else:
        reply.need_no_store(port)
        if port == PROXY:
            reply.need_cache("MISS")
    return reply, complete


def check_fixed_forecast_is_kept():
    """The request after a complete reply must be a HIT. If USNO fails at first,
    that is the third request; if it fails twice, there is nothing to keep."""
    kept = False
    for request in range(3):
        reply, complete = new_fixed_forecast(PROXY, {})
        if kept:
            reply.need(complete, "a complete reply was not kept")
            reply.need_cache(*SECOND)
            return
        if complete:
            reply.need_cache(*FIRST)
            kept = True
        elif request == 1:
            print("NOTE: without sun/moon data nothing may be kept, so no HIT of the forecast was checked")
            return


def check_time(port):
    more = {"check": time.time_ns()}    # makes every URL new, so that no cached reply answers
    fixed_tide(port, Z_0610, **more)
    fixed_tide(port, Z_0610, "2026-12-29T14:10:00+08:00", "2026-12-29T14:10:00+08:00", **more)
    fixed_tide(port, Z_0600, "2026-12-29T06:00:00Z", "2026-12-29T06:00:00+00:00", **more)
    for path, query, detail in (
            ("/api/tide", {**POINT, "start": "2026-12-29 14+08:60"}, "Invalid start datetime format"),
            ("/api/tide", {**POINT, "start": "2026-12-29T14:10:00+09:00+08:00"}, "Invalid start datetime format"),
            ("/api/tide/forecast", {**FORECAST, "date": "2026-12-29", "tz": "+14:01"}, "Invalid tz"),
            ("/api/tide/forecast", {**FORECAST, "date": "2026-12-29", "tz": "+0010"}, "Invalid tz")):
        reply = Reply(port, path, {**query, **more}, status=400)
        reply.need(str(reply.body.get("detail")).startswith(detail), f"unexpected error {reply.body}")
    new_fixed_forecast(port, more)
    check_current_tide(port, more)
    check_current_forecast(port, more)
    return f"port {port} serves v0.3.6"


def const():
    reply = Reply(PROXY, "/api/tide/const", CONST)
    for name in ("grid_lon", "z_m2_amp", "z_m2_ph"):
        value = reply.body.get(name)
        reply.need(isinstance(value, list) and len(value) == 1, f"{name} is not a list of one value")
        reply.number(value[0], name)
    return reply


def check_prime():
    replies = []
    for states in (FIRST, SECOND):      # the second reply shows that the first was stored
        for reply in (fixed_tide(PROXY, Z_0600), fixed_forecast(PROXY, OLD_EVENTS), const()):
            if reply.cache not in RENEWING:
                reply.need_cache(*states)
            replies.append(reply)
    # Only now, so that this never hides another failure.
    for reply in replies:
        if reply.cache in RENEWING:
            raise Renewing(f"{reply.name}: cache {reply.cache}")
    return "replies of v0.3.5 are in the cache"


def check_cache():
    """STALE and UPDATING are old replies as much as HIT, so what counts is the
    content; the cache status is checked in addition."""
    for states in (FIRST, SECOND):
        fixed_tide(PROXY, Z_0610).need_cache(*states)
    check_fixed_forecast_is_kept()
    check_current_tide(PROXY, {})
    check_current_forecast(PROXY, {})
    const().need_cache("HIT")           # anything else: was it purged?
    return "443 serves v0.3.6, also from the cache"


def check_recovered(port):
    more = {"check": time.time_ns()}
    fixed_tide(port, Z_0600, **more)
    fixed_forecast(port, OLD_EVENTS, **more)
    return f"port {port} serves v0.3.5"


def check_recovered_cache():
    for states in (FIRST, SECOND):      # v0.3.5 lets every reply be kept, with or without USNO's data
        fixed_tide(PROXY, Z_0600).need_cache(*states)
        fixed_forecast(PROXY, OLD_EVENTS).need_cache(*states)
    const().need_cache("HIT")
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
    except Renewing as exc:
        print(f"RETRY {name}: {exc}; the replies are right, but this is not the result needed", file=sys.stderr)
        return 3
    print(f"OK {name}: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
