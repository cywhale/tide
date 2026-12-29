"""Runs the v0.3.6 rollout blocks of dev_tpxo10/DEPLOYMENT_VM24.md in a sandbox.

tide_stop_first.sh and the smoke script are stubs that log their arguments
(tests/test_tide_stop_first.py covers the real one). The HTTP checks run with
the real curl against a local stand-in for nginx: a cache in front of the app
with the real TPXO10 store. Only their URL is rewritten.
"""
import hashlib
import os
import re
import shutil
import subprocess
import threading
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
LOG_CHECKS = 'time_checks() { echo "time_checks $*" >> "$LOG"; }; expect() { echo "expect $*" >> "$LOG"; }'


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

    def run(self, code, fail="", after_setup=LOG_CHECKS, url=None):
        self.log.write_text("")
        script = "\n".join([f"SHA={self.sha}", SETUP, after_setup, code]).replace("/home/odbadmin/tmp", str(self.home))
        if url:
            assert script.count('"https://$HOST:$port$path"') == 1
            script = script.replace('"https://$HOST:$port$path"', f'"{url}$path"')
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
    assert [x.split()[0] for x in log] == ["tide_stop_first.sh", "https_smoke.sh", "time_checks",
                                           "tide_stop_first.sh", "https_smoke.sh", "expect"]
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
    assert r.returncode != 0 and len(log) == ran and "OK recovered" not in r.stdout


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
    assert ACCEPT == "sleep 35\ncache_checks\n" and RECOVERED.startswith("sleep 35\n")
    assert "same `purge` command again" in SECTION[SECTION.index(RECOVERY):SECTION.index(RECOVERED)]


# ---------- the HTTP checks ----------

@pytest.fixture(scope="module")
def app():
    from fastapi.testclient import TestClient

    import src.tide_forecast as tf
    import tide_app
    if not STORE.exists():
        pytest.skip("TPXO10 store absent")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIDE_ZARR_PATH", str(STORE))
        mp.setattr(tf, "_fetch_usno_oneday", lambda *a: (None, ""))
        with TestClient(tide_app.app) as client:
            yield client


@pytest.fixture
def nginx(app):
    """nginx.version is what runs behind it; nginx.purge() empties the Tide
    entries; nginx.wrong is a status to report instead of the true one."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status = "HIT" if self.path in server.cache else "MISS"
            code, headers, body = server.cache.get(self.path) or server.backend(self.path)
            if code == 200 and "x-accel-expires" not in headers:
                server.cache[self.path] = code, headers, body
            self.send_response(code)
            if "cache-control" in headers:
                self.send_header("Cache-Control", headers["cache-control"])
            self.send_header("X-Api-Cache", server.wrong or status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    def backend(path):
        old = server.version == "v0.3.5"
        # What matters of v0.3.5: minutes do not count, and nothing is no-store.
        reply = app.get(re.sub(r"(start=\d{4}-\d\d-\d\dT\d\d):\d\d", r"\1:00", path) if old else path)
        return reply.status_code, {} if old else reply.headers, reply.content

    def purge():
        for path in [p for p in server.cache if not p.startswith("/api/tide/const")]:
            del server.cache[path]
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.cache, server.version, server.wrong, server.backend, server.purge = {}, "v0.3.5", None, backend, purge
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def check(box, nginx):
    def check(code):
        r, _ = box.run(code, after_setup="", url=nginx.url)
        return r
    return check


FAST_ACCEPT, FAST_RECOVERED = (block.replace("sleep 35\n", "") for block in (ACCEPT, RECOVERED))


def test_the_whole_rollout_and_its_recovery(nginx, check):
    assert check(PRIME).returncode == 0
    nginx.version = "v0.3.6"
    r = check("time_checks 443")
    assert r.returncode == 0 and "OK time_checks" in r.stdout, r.stderr
    r = check(FAST_ACCEPT)          # not purged: the old value is still served
    assert r.returncode != 0 and "no \"z\":[-16.415" in r.stderr and "OK cache_checks" not in r.stdout
    nginx.purge()
    r = check(FAST_ACCEPT)
    assert r.returncode == 0 and "OK cache_checks" in r.stdout, r.stderr
    nginx.version = "v0.3.5"
    assert check(FAST_RECOVERED).returncode != 0
    nginx.purge()
    r = check(FAST_RECOVERED)
    assert r.returncode == 0 and "OK recovered" in r.stdout, r.stderr


def test_time_checks_fail_on_v035_also_in_a_chain(check):
    for code in ("time_checks 443", "time_checks 443 && echo PASSED", "if time_checks 443; then echo PASSED; fi"):
        r = check(code)
        assert "OK time_checks" not in r.stdout and "PASSED" not in r.stdout and "FAIL" in r.stderr


def test_cache_checks_find_an_old_current_time(nginx, check):
    check(PRIME)
    check('expect 200 "" 443 /api/tide "${POINT[@]}"')      # v0.3.5: a stored "now"
    nginx.version = "v0.3.6"
    del nginx.cache[next(path for path in nginx.cache if "06:10" in path)]
    for code in (FAST_ACCEPT, "if cache_checks; then echo PASSED; fi"):
        r = check(code)
        assert "cache HIT, expected MISS" in r.stderr
        assert "OK cache_checks" not in r.stdout and "PASSED" not in r.stdout


@pytest.mark.parametrize("wrong", ["STALE", "UPDATING"])
def test_cache_checks_do_not_accept_other_states(nginx, check, wrong):
    check(PRIME)
    nginx.version, nginx.wrong = "v0.3.6", wrong
    nginx.purge()
    r = check(FAST_ACCEPT)
    assert r.returncode != 0 and f"cache {wrong}" in r.stderr


def test_cache_checks_notice_a_purged_const(nginx, check):
    nginx.version = "v0.3.6"
    r = check(FAST_ACCEPT)
    assert r.returncode != 0 and "const: cache MISS" in r.stderr
