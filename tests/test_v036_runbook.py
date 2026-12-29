"""Runs the v0.3.6 rollout blocks of dev_tpxo10/DEPLOYMENT_VM24.md in a sandbox.

tide_stop_first.sh and the smoke script are stubs that log their arguments
(tests/test_tide_stop_first.py covers the real one). conf/tide_rollout_checks.py
runs unchanged against a local stand-in for nginx: a cache in front of the app
with the real TPXO10 store. A wrapper of curl sends its requests there.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data" / "tpxo10.zarr"
TEXT = (ROOT / "dev_tpxo10" / "DEPLOYMENT_VM24.md").read_text()
SECTION = TEXT[TEXT.index("## v0.3.6 rollout"):TEXT.index("## v0.3.5 rollout")]
BLOCKS = re.findall(r"^```bash\n(.*?)^```", SECTION, flags=re.S | re.M)
SETUP, CANARY, INSTALL_DIR, INSTALL, HASH, PREVIEW, PRIME, DEPLOY, PURGE, ACCEPT, RECOVERY, RECOVERED = BLOCKS
STUB = '#!/bin/bash\necho "$(basename "$0") $*" >> "$LOG"\ncase " $FAIL " in *" $(basename "$0") "*) exit 1 ;; esac\n'
LOG_CHECKS = 'checks() { echo "checks $*" >> "$LOG"; }'
PYTHON = "/home/odbadmin/.pyenv/versions/py311/bin/python"
CURL = '''#!/bin/bash
for a in "$@"; do case "$a" in -k | --insecure) exit 99 ;; esac; done
url=${!#}
port=${url#https://eco.odb.ntu.edu.tw:}; port=${port%%/*}
case " $* " in *" --resolve eco.odb.ntu.edu.tw:$port:127.0.0.1 "*) ;; *) exit 98 ;; esac
exec REAL "${@:1:$#-1}" -H "X-Port: $port" "URL/${url#https://*/}"
'''


class Sandbox:
    def __init__(self, tmp):
        self.home, self.bin, self.log = tmp, tmp / "bin", tmp / "log"
        self.bin.mkdir()
        repo = tmp / "repo"
        (repo / "conf").mkdir(parents=True)
        for name in ("tide_stop_first.sh", "https_smoke.sh"):
            (repo / "conf" / name).write_text(STUB)
            (repo / "conf" / name).chmod(0o755)
        for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "new"]):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True)
        self.sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                                  text=True).stdout.strip()
        self.src = repo.rename(tmp / f"tide-v036-{self.sha}")

    def run(self, code, fail="", after_setup=LOG_CHECKS):
        self.log.write_text("")
        script = "\n".join([f"SHA={self.sha}", SETUP, after_setup, code]).replace("/home/odbadmin/tmp", str(self.home))
        assert script.count(PYTHON) == 1
        script = script.replace(PYTHON, sys.executable)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=dict(
            os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", LOG=str(self.log), FAIL=fail))
        return r, self.log.read_text().splitlines()


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


# ---------- the commands ----------

def test_deploy_and_recovery_use_the_same_work_and_v035(box):
    r, log = box.run(DEPLOY + RECOVERY)
    assert r.returncode == 0, r.stderr
    assert [x.split()[0] for x in log] == ["tide_stop_first.sh", "https_smoke.sh", "checks",
                                           "tide_stop_first.sh", "https_smoke.sh", "checks"]
    assert (log[2], log[5]) == ("checks time 443", "checks recovered 443")
    deploy, recover = log[0].split()[1:], log[3].split()[1:]
    assert (deploy[0], recover[0]) == ("deploy", "recover") and deploy[1:] == recover[1:]
    options = dict(zip(deploy[1::2], deploy[2::2]))
    assert options["--commit"] == box.sha and options["--src"] == str(box.src)
    assert options["--base"] == "4ec98e01d32760527e5fcdf416941e2256619deb"
    assert options["--work"].startswith(f"{box.home}/tide-v036-deploy-")


@pytest.mark.parametrize("code, fail, ran", [
    (DEPLOY, "tide_stop_first.sh", 1), (DEPLOY, "https_smoke.sh", 2), (CANARY, "https_smoke.sh", 1),
    ('WORK=x\n' + RECOVERY, "tide_stop_first.sh", 1), ('WORK=x\n' + RECOVERY, "https_smoke.sh", 2)])
def test_a_failure_ends_the_chain(box, code, fail, ran):
    r, log = box.run(code, fail)
    assert r.returncode != 0 and len(log) == ran


@pytest.mark.parametrize("state", ["status fails", "status fails with output", "rev-parse fails", "dirty", "other commit"])
def test_an_unverified_checkout_is_never_deployed(box, state):
    if state == "dirty":
        (box.src / "untracked").write_text("")
    elif state == "other commit":
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
                       cwd=box.src, check=True)
    else:
        command = state.split()[0]
        output = "echo x;" if state.endswith("output") else ""
        (box.bin / "git").write_text(f'#!/bin/bash\ncase " $* " in *" {command} "*) {output} exit 128 ;; esac\n'
                                     f'exec {shutil.which("git")} "$@"\n')
        (box.bin / "git").chmod(0o755)
    r, log = box.run(DEPLOY)
    assert r.returncode != 0 and "OK source" not in r.stdout and log == []


def test_the_owner_runs_a_verified_root_owned_copy_as_nginx():
    copy = "/run/tide-purge-v036/tide_cache_purge.py"
    digest = hashlib.sha256((ROOT / "conf" / "tide_cache_purge.py").read_bytes()).hexdigest()
    assert f'"{digest}  {copy}"' in HASH and "sha256sum -c" in HASH
    assert INSTALL.split()[1:8] == ["install", "-o", "root", "-g", "root", "-m", "0644"] and copy in INSTALL
    assert "-o root -g root -m 0755" in INSTALL_DIR
    for block, mode in ((PREVIEW, "preview"), (PURGE, "purge")):
        assert block.split()[1:] == ["-u", "nginx", "/usr/bin/python3", "-I", copy, mode]


def test_the_purge_follows_the_checks_and_comes_before_the_acceptance():
    order = [SECTION.index(block) for block in (PREVIEW, PRIME, DEPLOY, PURGE, ACCEPT)]
    assert order == sorted(order)
    assert (PRIME, ACCEPT, RECOVERED) == ("checks prime\n", "sleep 35\nchecks cache\n", "sleep 35\nchecks recovered-cache\n")
    assert CANARY.endswith("&& checks time 8041\n")
    assert "same `purge` command again" in SECTION[SECTION.index(RECOVERY):SECTION.index(RECOVERED)]


# ---------- the HTTP checks ----------

ASTRO = {"sundata": [{"phen": "Rise", "time": "06:28"}], "moondata": [{"phen": "Set", "time": "10:29"}]}


@pytest.fixture(scope="module")
def app():
    from fastapi.testclient import TestClient

    import src.tide_forecast as tf
    import tide_app
    if not STORE.exists():
        pytest.skip("TPXO10 store absent")

    def usno(day, lat, lon, tz_param, tzinfo):
        if client.usno_status:
            return None, client.usno_status
        return tf._read_usno(ASTRO, day, tzinfo)[0], ""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(STORE))
        mp.setattr(tf, "_fetch_usno_oneday", usno)
        with TestClient(tide_app.app) as client:
            client.usno_status = ""
            yield client
            client.usno_status = ""


def as_v035(path, body):
    """What matters of v0.3.5: the events of +05:45 come 15 minutes late."""
    if "/forecast" in path and "05:45" in path:
        for event in body["days"][0]["tide"]:
            event["time"] = (datetime.fromisoformat(event["time"]) + timedelta(minutes=15)).isoformat()
    return body


@pytest.fixture
def nginx(app):
    """nginx.version is what runs behind it; nginx.purge() empties the Tide
    entries; nginx.wrong is a cache status to report instead of the true one;
    nginx.tamper(path, headers, body) changes a reply of the app."""
    app.usno_status = ""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            proxied = self.headers["X-Port"] == "443"
            stored = server.cache.get(self.path) if proxied else None
            code, headers, body = stored or server.backend(self.path)
            if proxied and code == 200 and "x-accel-expires" not in headers:
                server.cache[self.path] = code, headers, body
            self.send_response(code)
            for name in ("cache-control", "x-accel-expires"):
                if name in headers and not (proxied and name == "x-accel-expires"):
                    self.send_header(name, headers[name])
            if proxied:
                self.send_header("X-Api-Cache", server.wrong or ("HIT" if stored else "MISS"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    def backend(path):
        old = server.version == "v0.3.5"
        # ... and minutes do not count, and nothing is no-store.
        reply = app.get(re.sub(r"(start=\d{4}-\d\d-\d\dT\d\d):\d\d", r"\1:00", path) if old else path)
        headers, body = dict(reply.headers), reply.content
        if old:
            headers, body = {}, json.dumps(as_v035(path, reply.json())).encode()
        if server.tamper and reply.status_code == 200:
            body = server.tamper(path, headers, json.loads(body))
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
        return reply.status_code, headers, body

    def purge():
        for path in [p for p in server.cache if not p.startswith("/api/tide/const")]:
            del server.cache[path]
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.cache, server.version, server.backend, server.purge = {}, "v0.3.5", backend, purge
    server.wrong = server.tamper = None
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    app.usno_status = ""
    server.shutdown()
    server.server_close()


@pytest.fixture
def check(box, nginx):
    shutil.copy(ROOT / "conf" / "tide_rollout_checks.py", box.src / "conf")
    (box.bin / "curl").write_text(CURL.replace("REAL", shutil.which("curl")).replace("URL/", nginx.url + "/"))
    (box.bin / "curl").chmod(0o755)

    def check(code):
        return box.run(code.replace("sleep 35\n", ""), after_setup="")[0]
    return check


@pytest.fixture
def deployed(nginx, check):
    """v0.3.6 is live, primed before and purged after."""
    assert check(PRIME).returncode == 0
    nginx.version = "v0.3.6"
    nginx.purge()
    return nginx


def passed(r, name):
    assert r.returncode == 0 and r.stdout.splitlines()[-1].startswith(f"OK {name}: "), r.stderr
    return True


def failed(r, *texts):
    assert r.returncode != 0 and "OK " not in r.stdout.replace("OK source", "") and "PASSED" not in r.stdout
    assert "Traceback" not in r.stderr and "FAIL" in r.stderr
    assert any(text in r.stderr for text in texts), r.stderr
    return True


def test_the_reference_events_are_the_turns_of_a_one_minute_series(app):
    """EVENTS from the constants and integer time arithmetic, not from the forecast."""
    import numpy as np

    import src.tide_forecast as tf
    checks = {}
    exec((ROOT / "conf" / "tide_rollout_checks.py").read_text().split("class Failed")[0], checks)
    amp, ph = tf._select_point_constants(checks["FORECAST"]["lon"], checks["FORECAST"]["lat"])
    start = datetime(2026, 12, 29, tzinfo=timezone(timedelta(hours=5, minutes=45)))
    first = (start - datetime(1992, 1, 1, tzinfo=timezone.utc)) // timedelta(minutes=1)
    z = tf.get_tide_series(amp, ph, tf.config.cons, (first + np.arange(-1, 1441)) / 1440, format="netcdf", unit="cm",
                           drop_mask=True)
    turns = [("HIGH" if z[k] > z[k - 1] else "LOW", f"{start + timedelta(minutes=k - 1):%H:%M}", round(float(z[k]), 2))
             for k in range(1, 1441) if (z[k] - z[k - 1]) * (z[k + 1] - z[k]) < 0]
    assert turns == checks["EVENTS"]


def test_the_whole_rollout_and_its_recovery(nginx, check):
    failed(check("checks time 443"), "expected -16.415")
    passed(check(PRIME), "prime")
    nginx.version = "v0.3.6"
    passed(check("checks time 443"), "time")
    failed(check(ACCEPT), "z = -13.352, expected -16.415")      # not purged: the old value is still served
    nginx.purge()
    passed(check(ACCEPT), "cache")
    passed(check(ACCEPT), "cache")                              # it can be repeated
    failed(check(PRIME), "expected -13.352")
    nginx.version = "v0.3.5"
    passed(check("checks recovered 443"), "recovered")
    failed(check(RECOVERED), "expected -13.352")
    nginx.purge()
    passed(check(RECOVERED), "recovered-cache")


def test_the_canary_must_send_both_headers(nginx, check):
    nginx.version = "v0.3.6"
    passed(check("checks time 8041"), "time")
    nginx.tamper = lambda path, headers, body: headers.pop("x-accel-expires", None) and body or body
    failed(check("checks time 8041"), "no X-Accel-Expires: 0")


def test_missing_sun_and_moon_data_is_no_failure_but_must_not_be_kept(app, deployed, check):
    app.usno_status = "USNO status: request failed"
    r = check(ACCEPT)
    assert passed(r, "cache") and "NOTE: USNO status: request failed" in r.stdout
    deployed.purge()
    deployed.tamper = lambda path, headers, body: headers.clear() or body if "date=" in path else body
    failed(check(ACCEPT), "no-store is False with meta.status 'USNO status: request failed'")


def test_an_old_stored_forecast_is_found(deployed, check):
    fixed = next(iter([p for p in deployed.cache if "/const" in p]))        # only /const is left after the purge
    assert list(deployed.cache) == [fixed]
    deployed.version = "v0.3.5"
    path = "/api/tide/forecast?lon=123.442&lat=25.086&date=2026-12-29&tz=%2B05:45"
    deployed.cache[path] = deployed.backend(path)
    deployed.version = "v0.3.6"
    failed(check(ACCEPT), "wrong tide events: LOW 02:13")


@pytest.mark.parametrize("wrong", ["STALE", "UPDATING", "HIT", "EXPIRED"])
def test_other_cache_states_are_not_accepted(deployed, check, wrong):
    deployed.wrong = wrong
    failed(check(ACCEPT), f"cache {wrong}, expected")


def test_a_stored_current_time_is_found(deployed, check):
    deployed.version = "v0.3.5"
    path = "/api/tide?lon0=123.124&lat0=23.241&mode=truncate"
    deployed.cache[path] = deployed.backend(path)
    deployed.version = "v0.3.6"
    failed(check(ACCEPT), "no Cache-Control: no-store")


def test_a_purged_const_is_noticed(deployed, check):
    deployed.cache.clear()
    failed(check(ACCEPT), "cache MISS, expected HIT")


# What the app might answer. Each case changes one kind of reply.

def is_now(path):
    return path.startswith("/api/tide?") and "start=" not in path


def is_today(path):
    return "/forecast?" in path and "date=" not in path


def is_fraction(path):
    return "/forecast?" in path and "05:45" in path


def change(which, edit):
    """`edit` changes the body in place, or returns another one."""
    def tamper(path, headers, body):
        if which(path):
            result = edit(body)
            return body if result is None else result
        return body
    return tamper


def shift(body, **delta):
    body["time"] = [(datetime.fromisoformat(body["time"][0]) + timedelta(**delta)).isoformat()]


def day(body):
    return body["days"][0]


def drop_no_store(path, headers, body):
    if is_now(path) or is_today(path):
        headers.pop("cache-control", None)      # X-Accel-Expires stays: nginx does not store it
    return body


def late(body):
    for event in day(body)["tide"]:
        event["time"] = (datetime.fromisoformat(event["time"]) + timedelta(minutes=15)).isoformat()


BAD = {
    "z is wrong": (change(is_now, lambda b: b.update(z=[99.999])), "when asked for"),
    "z is absurd": (change(is_now, lambda b: b.update(z=[99999])), "not a plausible number: 99999"),
    "z is slightly wrong": (change(is_now, lambda b: b.update(z=[b["z"][0] + 0.002])), "when asked for"),
    "z of every query but the known one is wrong": (
        change(lambda p: p.startswith("/api/tide?") and "06:10" not in p, lambda b: b.update(z=[99999])), "not a plausible"),
    "z is missing": (change(is_now, lambda b: b.pop("z") and None), "z is not a list of one value"),
    "z is null": (change(is_now, lambda b: b.update(z=[None])), "not a plausible number: None"),
    "z is NaN": (change(is_now, lambda b: b.update(z=[float("nan")])), "not a plausible number: nan"),
    "z is text": (change(is_now, lambda b: b.update(z=["1.0"])), "not a plausible number: '1.0'"),
    "z is true": (change(is_now, lambda b: b.update(z=[True])), "not a plausible number: True"),
    "z is empty": (change(is_now, lambda b: b.update(z=[])), "z is not a list of one value"),
    "no values at all": (change(is_now, lambda b: {}), "time is not a list of one value"),
    "time is missing": (change(is_now, lambda b: b.pop("time") and None), "time is not a list"),
    "time is no time": (change(is_now, lambda b: b.update(time=["now"])), "time is not a time: 'now'"),
    "time is null": (change(is_now, lambda b: b.update(time=[None])), "time is not a time: None"),
    "time is of the same minute but old": (change(is_now, lambda b: shift(b, seconds=-8)), "is not the current time"),
    "time is local": (change(is_now, lambda b: shift(b, hours=8)), "is not the current time"),
    "another place": (change(is_now, lambda b: b.update(longitude=[-157.9])), "wrong longitude"),
    "no no-store": (drop_no_store, "no Cache-Control: no-store"),
    "not JSON": (change(is_now, lambda b: b"<html>OK</html>"), "not JSON"),
    "truncated JSON": (change(is_now, lambda b: json.dumps(b).encode()[:-5]), "not JSON"),
    "a JSON list": (change(is_now, lambda b: [b]), "not a JSON object"),
    "empty body": (change(is_now, lambda b: b""), "not JSON"),
    "today: no events": (change(is_today, lambda b: day(b).update(tide=[])), "0 tide events"),
    "today: events null": (change(is_today, lambda b: day(b).update(tide=None)), "missing or malformed"),
    "today: no days": (change(is_today, lambda b: b.update(days=[])), "missing or malformed"),
    "today: days null": (change(is_today, lambda b: b.update(days=None)), "missing or malformed"),
    "today: no meta": (change(is_today, lambda b: b.pop("meta") and None), "missing or malformed"),
    "today: {}": (change(is_today, lambda b: {}), "missing or malformed"),
    "today: not JSON": (change(is_today, lambda b: b"OK"), "not JSON"),
    "today: another day": (change(is_today, lambda b: day(b).update(local_date="2026-12-01T00:00:00+00:00")), "another day"),
    "today: height null": (change(is_today, lambda b: day(b)["tide"][0].update(height=None)), "height is not a plausible"),
    "today: unknown event": (change(is_today, lambda b: day(b)["tide"][0].update(phen="MID")), "unknown event 'MID'"),
    "today: only HIGH": (change(is_today, lambda b: [e.update(phen="HIGH") for e in day(b)["tide"]] and None), "alternating"),
    "today: reversed": (change(is_today, lambda b: day(b)["tide"].reverse()), "alternating"),
    "today: silent loss of sun data": (change(is_today, lambda b: day(b).update(sun=None)), "without a meta.status"),
    "today: other status": (change(is_today, lambda b: b["meta"].update(status="boom")), "unknown meta.status"),
    "+05:45: events of v0.3.5": (change(is_fraction, late), "wrong tide events: LOW 02:13"),
    "+05:45: no events": (change(is_fraction, lambda b: day(b).update(tide=[])), "0 tide events"),
    "+05:45: one event missing": (change(is_fraction, lambda b: day(b)["tide"].pop() and None), "wrong tide events"),
    "+05:45: wrong height": (change(is_fraction, lambda b: day(b)["tide"][1].update(height=48.4)), "wrong tide events"),
}


@pytest.mark.parametrize("name", BAD)
def test_a_wrong_reply_is_never_accepted(deployed, check, name):
    deployed.tamper, *texts = BAD[name]
    failed(check(ACCEPT.replace("checks cache", "if checks cache; then echo PASSED; fi; checks cache")
                 if name in ("z is absurd", "today: no events") else ACCEPT), *texts)
    deployed.purge()
    if name != "no no-store":                                   # the same functions check the backend
        failed(check("checks time 443"), *texts)


def test_the_current_time_must_advance(app, deployed, check):
    """Both labels are within the slack of the clock and have the right z, but
    the second one is earlier."""
    seconds = [1.5, -1.5]

    def tamper(path, headers, body):
        if is_now(path):
            shift(body, seconds=seconds.pop(0))
            body["z"] = app.get(f"{path}&start={body['time'][0]}").json()["z"]
        return body
    deployed.tamper = tamper
    failed(check(ACCEPT), "the current time does not advance")
    assert seconds == []


def test_http_and_curl_errors_fail(deployed, check, box):
    usage = check("checks nothing")
    assert usage.returncode == 2 and "OK " not in usage.stdout.replace("OK source", "")
    (box.bin / "curl").write_text("#!/bin/bash\necho 'curl: (60) certificate problem' >&2\nexit 60\n")
    failed(check(ACCEPT), "certificate problem")
    (box.bin / "curl").write_text("#!/bin/bash\nprintf 'HTTP/1.1 502 Bad Gateway\\r\\n\\r\\n{}'\n")
    failed(check(ACCEPT), "HTTP 502, expected 200")
