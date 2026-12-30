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
SETUP, CANARY, INSTALL_DIR, INSTALL, HASH, PREVIEW, PRIME, DEPLOY, PURGE, ACCEPT, STATE, CONST, RECOVERY, RECOVERED = BLOCKS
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
        assert PYTHON in script
        script = script.replace(PYTHON, sys.executable)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=dict(
            os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", LOG=str(self.log), FAIL=fail))
        return r, self.log.read_text().splitlines()


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


# ---------- the commands ----------

def test_deploy_and_recovery_use_the_same_work_and_v035(box):
    r, log = box.run(PRIME + DEPLOY + RECOVERY)
    assert r.returncode == 0, r.stderr
    assert log.pop(0) == "checks prime"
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
    r, log = box.run("PRIMED=$SHA\n" + code, fail)
    assert r.returncode != 0 and len(log) == ran


@pytest.mark.parametrize("prime", ["", "PRIMED=$SHA\nchecks() { return 1; }\n" + PRIME, "checks() { return 3; }\n" + PRIME * 2,
                                   "checks() { return 2; }\n" + PRIME, "PRIMED=$OLD_SHA\n"])
def test_nothing_is_stopped_without_an_ok_of_prime(box, prime):
    r, log = box.run(prime + DEPLOY)
    assert r.returncode != 0 and log == [] and "FAIL: no OK prime; nothing was stopped" in r.stderr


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
    r, log = box.run("PRIMED=$SHA\n" + DEPLOY)
    assert r.returncode != 0 and "no OK prime" not in r.stderr and "OK source" not in r.stdout and log == []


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
    assert (PRIME, ACCEPT, RECOVERED) == ("PRIMED=\nchecks prime && PRIMED=$SHA\n", "sleep 35\nchecks cache\n", "sleep 35\nchecks recovered-cache\n")
    assert CANARY.endswith("&& checks time 8041\n")
    assert "same `purge` command again" in SECTION[SECTION.index(RECOVERY):SECTION.index(RECOVERED)]


@pytest.fixture
def later(box, tmp_path):
    """v0.3.6 is live and v0.3.5 is to come back: run(change) runs STATE after
    `change`, a shell command with $REL, $WORK, and the stubs in $SRC/conf."""
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=box.src, check=True,
                              capture_output=True, text=True).stdout.strip()
    manifest = subprocess.run(["bash", str(ROOT / "conf" / "replace_runtime_files.sh"), "manifest"],
                              check=True, capture_output=True, text=True).stdout.split()
    files = [f for f in subprocess.run(["git", "ls-files", "tide_app.py", "__init__.py", "src", "conf/start_app.sh",
                                        "conf/ecosystem.config.js"], cwd=ROOT, check=True, capture_output=True,
                                       text=True).stdout.split()]
    assert len(files) == 15 and len(manifest) == 6 and set(manifest) < set(files)
    shutil.copy(ROOT / "conf" / "replace_runtime_files.sh", box.src / "conf")
    for name, output in (("pm2_restart_check.sh", "OK daemon-only"), ("pm2_app_lifecycle.sh", "${STATUS:-online 7 1}")):
        (box.src / "conf" / name).write_text(STUB + f'echo "{output}"\n')
        (box.src / "conf" / name).chmod(0o755)
    rel, work, commits = tmp_path / "rel", tmp_path / "work", []
    for version, target, copied in (("old", work / "backup", manifest), ("new", rel, files)):
        for f in files:
            (box.src / f).parent.mkdir(exist_ok=True)
            (box.src / f).write_text("" if f == "src/__init__.py" else f"{version if f in manifest else 'same'} {f}\n")
        git("add", "-A")
        git("commit", "-qm", version)
        commits.append(git("rev-parse", "HEAD"))
        for f in copied:
            (target / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(box.src / f, target / f)
    (work / "backup.sha256").write_text("".join(
        f"{hashlib.sha256((work / 'backup' / f).read_bytes()).hexdigest()}  {f}\n" for f in manifest))
    box.src = box.src.rename(box.home / f"tide-v036-{commits[1]}")
    box.sha = commits[1]
    first, rest = STATE.split("\n", 1)
    assert first == "WORK=/home/odbadmin/tmp/tide-v036-deploy-20261230T075258"

    def run(change="", fail=""):
        return box.run(f"OLD_SHA={commits[0]} REL={rel} WORK={work}\n{change}\n{rest}", fail)
    return run


def test_going_back_later_starts_with_a_look_that_changes_nothing(box, later):
    r, log = later()
    assert r.returncode == 0 and r.stdout.splitlines()[-1].startswith("OK state: "), r.stderr
    assert [line.split()[:2] for line in log] == [["pm2_restart_check.sh", "--daemon-only"], ["pm2_app_lifecycle.sh", "status"]]
    assert subprocess.run(["git", "status", "--porcelain"], cwd=box.src, capture_output=True, text=True).stdout == ""


@pytest.mark.parametrize("change, fail", [
    ('echo x >> "$REL/src/config.py"', ""),                         # production is neither version
    ('cp "$WORK/backup/tide_app.py" "$REL/"', ""),                  # half of it is v0.3.5
    ('echo x >> "$REL/src/__init__.py"', ""),
    ('echo x >> "$WORK/backup/tide_app.py"', ""),                   # a backup is damaged
    ('printf "" > "$WORK/backup.sha256"', ""),
    ("OLD_SHA=$SHA", ""),                                           # the backups are of another version
    ('echo x > "$SRC/untracked"', ""),
    ("", "pm2_restart_check.sh"), ("", "pm2_app_lifecycle.sh"), ('export STATUS="stopped 0 1"', "")])
def test_any_doubt_about_the_state_ends_the_look(later, change, fail):
    r, log = later(change, fail)
    assert r.returncode != 0 and "OK state" not in r.stdout
    if fail == "pm2_restart_check.sh":                              # an unhealthy daemon: no pm2 command
        assert len(log) == 1


# ---------- when to recover ----------

def _situations():
    """{first cell: second cell} of the table that decides about a failure."""
    recovery = SECTION[SECTION.index("### v0.3.6 recovery"):]
    rows = re.findall(r"^\| (.+?) \| (.+) \|$", recovery[:recovery.index("**Going back later.**")], flags=re.M)
    return dict(rows[1:])


def _then(*words):
    found = [then for situation, then in _situations().items() if all(word in situation for word in words)]
    assert len(found) == 1, words
    return found[0]


def test_only_a_failure_of_the_deployment_itself_leads_to_a_recovery():
    assert [then for then in _situations().values() if then.startswith("**Recover**")] == [_then("After the stop")]
    core = next(s for s in _situations() if s.startswith("After the stop"))
    assert "HTTPS smoke" in core and "`checks time 443`" in core and "purge" not in core and "checks cache" not in core
    assert "same shell" in _then("After the stop") and "`WORK` of this attempt" in _then("After the stop")
    assert "daemon is healthy" in _then("After the stop")
    for words in (("Before the stop",), ("Only the purge or `checks cache`", "`OK time`"), ("by hand",)):
        assert _then(*words).startswith("**No recovery.**"), words
    assert "no `pm2` command and copy no file" in _then("daemon", "backups", "refuses or fails")
    assert "new authorization" in _then("deployment is over")


def test_a_missing_next_line_is_an_unknown_state_and_not_a_refusal():
    """A killed script may print nothing although tide is already stopped."""
    unknown = _then("no `NEXT` line")
    assert "unknown" in unknown and "no recovery" in unknown and "owner decides" in unknown
    before = next(s for s in _situations() if s.startswith("Before the stop"))
    assert "for certain" in before and "no `NEXT`" not in before
    recovery = SECTION[SECTION.index("### v0.3.6 recovery"):]
    look = recovery[recovery.index("**A missing `NEXT` line"):recovery.index("**Going back later.**")]
    assert "not assume that v0.3.5 still runs" in " ".join(look.split())
    order = [look.index(what) for what in ("--daemon-only", "status --name tide", "runtime\nfiles", "verify-backup", "log of `tide`")]
    assert order == sorted(order)                       # the pm2 command only after the daemon was seen
    assert "tide_release" not in look and "```" not in look


def test_the_script_says_which_side_of_the_stop_it_is_on():
    """The table tells the two apart by the NEXT line of conf/tide_stop_first.sh."""
    script = (ROOT / "conf" / "tide_stop_first.sh").read_text()
    assert "NEXT: tide was not stopped and nothing was changed." in script
    assert "NEXT: tide may be stopped. Run '$0 recover'" in script


def test_going_back_later_needs_its_own_steps_in_this_order():
    recovery = SECTION[SECTION.index("### v0.3.6 recovery"):]
    order = [recovery.index(block) for block in (STATE, CONST, RECOVERY, RECOVERED)]
    assert order == sorted(order)
    before = recovery[recovery.index("**Going back later.**"):recovery.index(RECOVERY)]
    assert before.index("owner has authorized") < before.index(STATE)
    for block in (STATE, CONST, RECOVERY, RECOVERED):
        assert "checks prime" not in block and "tide_cache_purge" not in block
    assert "Do not use `checks prime` for this" in before


# ---------- the HTTP checks ----------

DOWN = "USNO status: request failed"
ASTRO = {"sundata": [{"phen": "Rise", "time": "06:28"}], "moondata": [{"phen": "Set", "time": "10:29"}]}


@pytest.fixture(scope="module")
def app():
    from fastapi.testclient import TestClient

    import src.tide_forecast as tf
    import tide_app
    if not STORE.exists():
        pytest.skip("TPXO10 store absent")

    def usno(day, lat, lon, tz_param, tzinfo):
        status = client.usno_status
        if isinstance(status, list):            # one for each request, then none
            status = status.pop(0) if status else ""
        if status:
            return None, status
        return tf._read_usno(ASTRO, day, tzinfo)[0], ""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(STORE))
        mp.setattr(tf, "_fetch_usno_oneday", usno)
        with TestClient(tide_app.app) as client:
            client.usno_status = ""
            yield client
            client.usno_status = ""


def as_v035(path, body, label):
    """What matters of v0.3.5: the z of the full hour with the time as asked,
    and the events of +05:45 come 15 minutes late."""
    if path.startswith("/api/tide?"):
        body["time"] = label
    if "/forecast" in path and "05:45" in path:
        for event in body["days"][0]["tide"]:
            event["time"] = (datetime.fromisoformat(event["time"]) + timedelta(minutes=15)).isoformat()
    return body


@pytest.fixture
def nginx(app):
    """nginx.version is what runs behind it; nginx.purge() empties the Tide
    entries; nginx.report(path, status) gives the cache status to report instead
    of the true one, None for no header; nginx.keeps is whether it stores;
    nginx.tamper(path, headers, body) changes a reply of the app."""
    app.usno_status = ""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            proxied = self.headers["X-Port"] == "443"
            stored = server.cache.get(self.path) if proxied else None
            code, headers, body = stored or server.backend(self.path)
            if proxied and code == 200 and "x-accel-expires" not in headers and server.keeps:
                server.cache[self.path] = code, headers, body
            self.send_response(code)
            for name in ("cache-control", "x-accel-expires"):
                if name in headers and not (proxied and name == "x-accel-expires"):
                    self.send_header(name, headers[name])
            status = "HIT" if stored else "MISS"
            status = server.report(self.path, status) if server.report else status
            if proxied and status:
                self.send_header("X-Api-Cache", status)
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
            headers, body = {}, json.dumps(as_v035(path, reply.json(), app.get(path).json().get("time"))).encode()
        if server.tamper and reply.status_code == 200:
            body = server.tamper(path, headers, json.loads(body))
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
        return reply.status_code, headers, body

    def purge():
        for path in [p for p in server.cache if not p.startswith("/api/tide/const")]:
            del server.cache[path]
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.cache, server.version, server.backend, server.purge = {}, "v0.3.5", backend, purge
    server.report, server.tamper, server.keeps = None, None, True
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


def test_const_is_made_a_hit_before_going_back_later(nginx, check):
    """The baseline is the very request of recovered-cache; prime cannot give it."""
    nginx.version = "v0.3.6"
    failed(check(PRIME), "expected -13.352")
    nginx.cache.clear()                                         # /const has expired since the deployment
    r = check(CONST)
    passed(r, "const")
    [stored] = nginx.cache
    assert f"https://eco.odb.ntu.edu.tw{stored}`" in SECTION
    assert [line for line in r.stdout.splitlines() if "cache" in line] == [f"{stored}: cache MISS", f"{stored}: cache HIT"]
    nginx.version = "v0.3.5"
    nginx.purge()
    passed(check(RECOVERED), "recovered-cache")


def test_the_const_baseline_gives_up_after_three_requests(nginx, check):
    nginx.version, asked = "v0.3.6", []
    for status in ("MISS", "STALE", None):
        asked.clear()
        nginx.report = lambda path, _: asked.append(path) or status
        failed(check(CONST.replace("time.sleep(5)", "pass")), "no HIT in 3 requests")
        assert len(asked) == 3
    nginx.report = None
    nginx.cache.clear()
    nginx.tamper = lambda path, headers, body: {**body, "z_m2_amp": [None]}
    failed(check(CONST), "z_m2_amp is not a plausible number")


def test_an_expired_const_is_told_from_a_failed_recovery(nginx, check):
    """/const comes last: if only it fails, every value of v0.3.5 has passed."""
    passed(check("checks prime\n" + RECOVERED), "recovered-cache")
    for path in [p for p in nginx.cache if "/const" in p]:
        del nginx.cache[path]
    r = check(RECOVERED)
    failed(r, "cache MISS, expected HIT")
    assert r.stderr.startswith("FAIL recovered-cache: /api/tide/const?")
    nginx.version = "v0.3.6"                                    # a real failure names another URL
    nginx.purge()
    r = check(RECOVERED)
    failed(r, "expected -13.352")
    assert "/api/tide/const" not in r.stderr


def test_the_canary_must_send_both_headers(nginx, check):
    nginx.version = "v0.3.6"
    passed(check("checks time 8041"), "time")
    nginx.tamper = lambda path, headers, body: headers.pop("x-accel-expires", None) and body or body
    failed(check("checks time 8041"), "no X-Accel-Expires: 0")


def test_missing_sun_and_moon_data_is_no_failure(app, nginx, check):
    app.usno_status = DOWN
    r = check(PRIME)                                            # v0.3.5 lets it be kept, too
    passed(r, "prime")
    nginx.version = "v0.3.6"
    nginx.purge()
    r = check("checks time 8041")
    assert passed(r, "time") and f"NOTE: {DOWN}" in r.stdout
    r = check(ACCEPT)
    assert passed(r, "cache") and f"NOTE: {DOWN}" in r.stdout and "no HIT of the forecast was checked" in r.stdout
    assert not [path for path in nginx.cache if "/forecast" in path]
    nginx.version = "v0.3.5"
    nginx.purge()
    passed(check(RECOVERED), "recovered-cache")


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
    deployed.report = lambda path, status: wrong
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


# ---------- which replies are kept (F16) ----------

def reports(which, *states):
    """The cache states of the first requests for `which`; the true ones after."""
    states = list(states)
    return lambda path, status: states.pop(0) if which(path) and states else status


def is_fixed(path):
    return path.startswith("/api/tide?") and "start=2026-12-29T06:10" in path


def is_fraction(path):
    return "/forecast?" in path and "05:45" in path


NOT_KEPT = {
    "tide": (is_fixed, "MISS", "MISS"),
    "forecast": (is_fraction, "MISS", "MISS"),
    "both": (lambda path: "/const" not in path, "MISS", "MISS", "MISS", "MISS"),
    **{f"{name}, {place} {state}": (which, *["MISS"] * (place == "second"), state)
       for name, which in (("tide", is_fixed), ("forecast", is_fraction)) for place in ("first", "second")
       for state in (None, "STALE", "UPDATING", "EXPIRED", "BYPASS")},
}


@pytest.mark.parametrize("name", NOT_KEPT)
def test_a_cache_that_does_not_work_is_noticed(nginx, check, name):
    which, *states = NOT_KEPT[name]
    wrong = f"cache {states[-1] or 'unknown'}, expected"
    passed(check("checks prime"), "prime")                      # keeps /const
    nginx.purge()
    nginx.report = reports(which, *states)
    failed(check(RECOVERED), wrong)
    nginx.version = "v0.3.6"
    nginx.purge()
    nginx.report = reports(which, *states)
    failed(check(ACCEPT), wrong)


def test_prime_may_be_repeated_only_while_an_entry_is_renewed(nginx, check):
    def result(code=PRIME):
        r = check(code)
        assert "OK prime" not in r.stdout or r.returncode == 0
        return r.returncode, "RETRY prime" in r.stderr, "FAIL prime" in r.stderr
    for which in (is_fixed, is_fraction, lambda path: "/const" in path):
        for states in (["STALE"], ["UPDATING"], ["EXPIRED"], ["MISS", "UPDATING"], ["STALE", "STALE"]):
            nginx.report = reports(which, *states)
            assert result() == (3, True, False)
            passed(check(PRIME), "prime")                       # the second try
    # Together with anything else, it is a failure.
    for others in ([None], ["MISS", "MISS"], ["BYPASS"], ["HIT", None]):
        first, second = reports(is_fixed, "STALE"), reports(is_fraction, *others)
        nginx.report = lambda path, status: second(path, first(path, status))
        assert result() == (1, False, True)
    for which, edit in ((is_fraction, lambda b: day(b)["tide"][3].update(height=1)), (is_fraction, lambda b: b"{"),
                        (is_fixed, lambda b: b.update(z=[-13.4])), (is_fixed, lambda b: shift(b, minutes=-10))):
        nginx.purge()
        nginx.tamper, nginx.report = change(which, edit), lambda path, status: "STALE"
        assert result() == (1, False, True)


def without(name, which=is_fraction):
    return lambda path, headers, body: which(path) and headers.pop(name, None) and body or body


def test_the_canary_needs_both_headers_if_usno_fails(app, nginx, check):
    nginx.version, app.usno_status = "v0.3.6", DOWN
    passed(check("checks time 8041"), "time")
    nginx.tamper = without("x-accel-expires")
    failed(check("checks time 8041"), "05:45&check", "no X-Accel-Expires: 0")
    nginx.tamper = without("cache-control")
    failed(check("checks time 8041"), "no Cache-Control: no-store")
    nginx.tamper, app.usno_status = None, ""
    nginx.tamper = lambda path, headers, body: is_fraction(path) and headers.update({"x-accel-expires": "0"}) or body
    failed(check("checks time 8041"), "a complete reply must not be no-store")


def test_nginx_must_not_keep_a_forecast_without_usno(app, deployed, check):
    app.usno_status = DOWN
    deployed.report = reports(is_fraction, "HIT")
    failed(check(ACCEPT), "cache HIT, expected MISS")
    deployed.report = reports(is_fraction, "MISS", "HIT")
    failed(check(ACCEPT), "cache HIT, expected MISS")
    deployed.report, deployed.tamper = None, without("cache-control")
    failed(check(ACCEPT), "no Cache-Control: no-store")
    deployed.tamper = lambda path, headers, body: is_fraction(path) and headers.clear() or body
    failed(check(ACCEPT), "no Cache-Control: no-store")


def test_usno_comes_back_between_the_requests(app, deployed, check):
    app.usno_status = [DOWN]
    r = check(ACCEPT)
    assert passed(r, "cache") and r.stdout.count("NOTE") == 1
    assert [path for path in deployed.cache if is_fraction(path)]
    for states in (["MISS", "MISS", "MISS"], ["MISS", "STALE"], ["MISS", None], ["MISS", "MISS", "UPDATING"]):
        deployed.purge()
        app.usno_status, deployed.report = [DOWN], reports(is_fraction, *states)
        failed(check(ACCEPT), f"cache {states[-1] or 'unknown'}, expected")
    # Another user's request may have stored the complete reply in between.
    deployed.purge()
    app.usno_status, deployed.report = [DOWN], reports(is_fraction, "MISS", "HIT", "HIT")
    passed(check(ACCEPT), "cache")


@pytest.mark.parametrize("states", [["", DOWN], [DOWN, "", DOWN]])
def test_a_complete_forecast_must_be_kept_when_usno_fails_later(app, deployed, check, states):
    app.usno_status, deployed.keeps = states, False
    deployed.report = lambda path, status: "HIT" if is_fixed(path) or "/const" in path else status
    failed(check(ACCEPT), "a complete reply was not kept")


# ---------- the labels (F15) ----------

def moved(text, hours):
    return datetime.fromisoformat(text).astimezone(timezone(timedelta(hours=hours))).isoformat()


def relabel(body):
    """The same moments, all told in +06:00."""
    body["meta"]["timezone"], day(body)["local_date"] = "+06:00", "2026-12-29T00:00:00+06:00"
    return other_events(body)


def other_events(body, which=slice(None)):
    for event in day(body)["tide"][which]:
        event["time"] = moved(event["time"], 6)


def naive_event(body):
    day(body)["tide"][2]["time"] = day(body)["tide"][2]["time"][:19]


def next_day(body):
    for event in day(body)["tide"]:
        event["time"] = event["time"].replace("-29T", "-30T")


LABELS = {
    "all in +06:00": (is_fraction, relabel, "expected 2026-12-29T00:00:00+05:45"),
    "events in +06:00": (is_fraction, other_events, "event without the offset +05:45"),
    "one event in +06:00": (is_fraction, lambda b: other_events(b, slice(1, 2)), "event without the offset +05:45"),
    "event without offset": (is_fraction, naive_event, "event without the offset +05:45"),
    "events of the next day": (is_fraction, next_day, "event on another day"),
    "meta.timezone +06:00": (is_fraction, lambda b: b["meta"].update(timezone="+06:00"), "meta.timezone is '+06:00'"),
    "meta.timezone null": (is_fraction, lambda b: b["meta"].update(timezone=None), "meta.timezone is None"),
    "meta.timezone missing": (is_fraction, lambda b: b["meta"].pop("timezone") and None, "missing or malformed"),
    **{f"local_date {date}": (is_fraction, lambda b, date=date: day(b).update(local_date=date), text) for date, text in (
        ("2026-12-28T00:00:00+05:45", "event on another day"), ("2026-12-29T01:00:00+05:45", "no midnight"),
        ("2026-12-29T00:00:01+05:45", "no midnight"), ("2026-12-29T00:00:00+06:00", "meta.timezone is '+05:45'"),
        ("2026-12-28T18:15:00+00:00", "no midnight"), ("2026-12-29T00:00:00", "no midnight"), ("2026-12-29", "no midnight"))},
    **{f"time {label}": (is_fixed, lambda b, label=label: b.update(time=[label]),
                         f"the time is {label}, expected 2026-12-29T06:10:00+00:00") for label in (
        "1990-01-01T06:10:00+00:00", "2026-12-30T06:10:00+00:00", "2026-12-29T06:00:00+00:00", "2026-12-29T06:11:00+00:00",
        "2026-12-29T06:10:01+00:00", "2026-12-29T14:10:00+08:00", "2026-12-29T06:10:00+08:00", "2026-12-29T06:10:00")},
}


@pytest.mark.parametrize("name", LABELS)
def test_right_values_with_a_wrong_label_are_never_accepted(nginx, check, name):
    which, edit, text = LABELS[name]
    passed(check("checks prime"), "prime")                      # keeps /const
    nginx.tamper = change(which, edit)
    for version, commands in (("v0.3.5", (PRIME, "checks recovered 443", RECOVERED)), ("v0.3.6", ("checks time 443", ACCEPT))):
        nginx.version = version
        for command in commands:
            nginx.purge()
            failed(check(command), text)


def test_the_real_forecast_of_another_offset_is_not_accepted(app, deployed, check):
    """+06:00 has the first low at 02:13:17+06:00: 01:58:17+05:45, so close to
    the right 01:58:33+05:45 that only the offset tells."""
    def tamper(path, headers, body):
        return app.get(path.replace("05:45", "06:00")).json() if is_fraction(path) else body
    deployed.tamper = tamper
    for command in ("checks time 443", "checks time 8041", ACCEPT):
        failed(check(command), "local_date is 2026-12-29 00:00:00+06:00, expected 2026-12-29T00:00:00+05:45")


@pytest.mark.parametrize("asked, label, wrong", [
    ("14:10:00%2B08:00", "2026-12-29T14:10:00+08:00", "2026-12-29T06:10:00+00:00"),
    ("06:00:00Z", "2026-12-29T06:00:00+00:00", "2026-12-29T06:10:00+00:00")])
def test_every_fixed_query_has_its_own_label(nginx, check, asked, label, wrong):
    nginx.version = "v0.3.6"
    nginx.tamper = change(lambda path: f"T{asked}" in path, lambda b: b.update(time=[wrong]))
    failed(check("checks time 443"), f"the time is {wrong}, expected {label}")


# What the app might answer. Each case changes one kind of reply.

def is_now(path):
    return path.startswith("/api/tide?") and "start=" not in path


def is_today(path):
    return "/forecast?" in path and "date=" not in path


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
    "today: other timezone": (change(is_today, lambda b: b["meta"].update(timezone="+08:00")), "meta.timezone is '+08:00'"),
    "today: no midnight": (change(is_today, lambda b: day(b).update(local_date=day(b)["local_date"].replace("T00", "T01"))),
                           "no midnight"),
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
