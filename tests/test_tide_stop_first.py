"""Rehearses conf/tide_stop_first.sh with the real pm2_app_lifecycle.sh and
replace_runtime_files.sh in a sandbox: a temporary PM2_HOME with a stand-in
daemon and pm2, and a dummy tide app of real processes (a master that listens
on a port and two workers), next to a dummy app that must never be touched.

The dummy master logs the version of every file of the release when it starts
and when it is stopped, so a file replaced under a running app shows up.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("tide_stop_first.sh", "pm2_app_lifecycle.sh", "replace_runtime_files.sh")
MANIFEST = subprocess.run([ROOT / "conf/replace_runtime_files.sh", "manifest"], capture_output=True, text=True,
                          check=True).stdout.split()
OTHERS = ["__init__.py", "conf/ecosystem.config.js", "src/config.py", "src/query_planner.py"]
OLD, NEW = ["old"] * len(MANIFEST), ["new"] * len(MANIFEST)

# The dummy app. `trouble` in the sandbox changes how it behaves.
APP = r'''#!/usr/bin/env python3
import os, signal, socket, sys, time
from pathlib import Path
box = Path(__file__).resolve().parent
trouble = (box / "trouble").read_text().split() if (box / "trouble").exists() else []
manifest = (box / "manifest").read_text().split()
def log(what):
    versions = [(box / "rel" / f).read_text().split()[0] for f in manifest]
    with open(box / "app.log", "a") as f:
        f.write(" ".join([what, *versions]) + "\n")
log("start")
new = (box / "rel/tide_app.py").read_text().startswith("new")
if new and "new-does-not-boot" in trouble:
    sys.exit(3)
if not (new and "new-does-not-listen" in trouble):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(sys.argv[2])))
    s.listen()
kids = []
for _ in range(1 if new and "new-has-one-worker" in trouble else 2):
    pid = os.fork()
    if not pid:
        time.sleep(120)
        os._exit(0)
    kids.append(pid)
def stop(*_):
    log("stop")
    for k in kids[1:] if "orphan" in trouble else kids:
        os.kill(k, signal.SIGKILL)
        os.waitpid(k, 0)
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
time.sleep(120)
'''

FAKE_PM2 = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
box = Path(__file__).resolve().parent.parent
state = Path(os.environ["PM2_HOME"]) / "state.json"
apps = json.loads(state.read_text())
with open(box / "pm2.log", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
for a in apps:
    if a["status"] == "online" and not alive(a["pid"]):
        a.update(status="errored", pid=0)
cmd = sys.argv[1]
if cmd == "jlist":
    print(json.dumps([{"name": a["name"], "pid": a["pid"],
                       "pm2_env": {"status": a["status"], "restart_time": 3}} for a in apps]))
elif cmd in ("stop", "restart"):
    a = next(a for a in apps if a["name"] == sys.argv[2])
    if a["pid"]:
        os.kill(a["pid"], signal.SIGTERM)
        while alive(a["pid"]):
            time.sleep(0.02)
    a.update(status="stopped", pid=0)
    if cmd == "restart":
        p = subprocess.Popen([box / "gunicorn", "tide_app:app", os.environ["APP_PORT"]], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        a.update(status="online", pid=p.pid)
        time.sleep(0.3)
else:
    sys.exit("unexpected pm2 " + cmd)
state.write_text(json.dumps(apps))
'''

# The real process table without tide_app processes of the host, if any.
PS = '''#!/bin/bash
table=$(/bin/ps "$@") || exit   # read first: a filter that already runs would list itself
awk -v b='@BOX@' '!/tide_app/ || index($0, b)' <<< "$table"
'''

DAEMON = "import socket, sys, time; s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(); time.sleep(300)"

# mv or cp that fails from call number $FAIL_FROM on.
FLAKY = '''#!/bin/bash
n=$(( $(cat "@BOX@/@NAME@.count" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "@BOX@/@NAME@.count"
[ "$n" -lt "$FAIL_FROM" ] || { echo "@NAME@: no space left" >&2; exit 1; }
exec /bin/@NAME@ "$@"
'''


def _script(path, text):
    path.write_text(text)
    path.chmod(0o755)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Sandbox:
    def __init__(self):
        # Short: PM2_HOME/rpc.sock must fit a Unix socket path.
        self.box = Path(subprocess.run(["mktemp", "-d", "/tmp/tsf.XXXXXX"], capture_output=True, text=True,
                                       check=True).stdout.strip()).resolve()
        self.rel, self.src, self.pm2_home = self.box / "rel", self.box / "src", self.box / "pm2"
        self.work = self.box / "work"
        self.bin = self.box / "bin"
        for d in (self.rel / "src", self.rel / "conf", self.src / "src", self.src / "conf", self.pm2_home, self.bin):
            d.mkdir(parents=True)
        self.port, self.canary = _free_port(), _free_port()
        (self.box / "manifest").write_text("\n".join(MANIFEST))
        _script(self.box / "gunicorn", APP)
        _script(self.bin / "pm2", FAKE_PM2)
        _script(self.bin / "ps", PS.replace("@BOX@", str(self.box)))
        self.procs = []

        self.git("init", "-q")
        for version in ("ancient", "old", "new"):
            for f in MANIFEST + OTHERS:
                (self.src / f).write_text(f"{version if f in MANIFEST else 'same'} {f}\n")
            for name in SCRIPTS:
                shutil.copy(ROOT / "conf" / name, self.src / "conf")
            self.git("add", ".")
            self.git("commit", "-q", "--allow-empty", "-m", version)
            sha = self.git("rev-parse", "HEAD")
            setattr(self, version, sha)
        # The oldest version allowed as a base is this sandbox's "old".
        script = self.src / "conf/tide_stop_first.sh"
        text, n = re.subn(r"^SSRF_FIX=\w+", f"SSRF_FIX={self.old}", script.read_text(), flags=re.M)
        assert n == 1
        script.write_text(text)
        self.git("commit", "-qam", "new")
        self.new = self.git("rev-parse", "HEAD")

        self.release(*OLD)
        for f in OTHERS:
            shutil.copy(self.src / f, self.rel / f)
        self.start_daemon()
        gateway = subprocess.Popen(["sleep", "300"])
        self.procs.append(gateway)
        self.gateway = {"name": "gateway", "status": "online", "pid": gateway.pid}
        (self.pm2_home / "state.json").write_text(json.dumps(
            [self.gateway, {"name": "tide", "status": "stopped", "pid": 0}]))
        self.pm2("restart", "tide")
        self.wait_listening()
        (self.box / "pm2.log").write_text("")

    def git(self, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=self.src,
                              check=True, capture_output=True, text=True).stdout.strip()

    def start_daemon(self):
        title = f"PM2 v5.4.2: God Daemon ({self.pm2_home})"
        self.daemon = subprocess.Popen([title, "-c", DAEMON, str(self.pm2_home / "rpc.sock")],
                                       executable=sys.executable)
        self.procs.append(self.daemon)
        while not (self.pm2_home / "rpc.sock").exists():
            assert self.daemon.poll() is None
            time.sleep(0.02)
        (self.pm2_home / "pm2.pid").write_text(str(self.daemon.pid))

    def env(self, **extra):
        return dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", PM2_HOME=str(self.pm2_home),
                    APP_PORT=str(self.port), **extra)

    def pm2(self, *args):
        subprocess.run([self.bin / "pm2", *args], env=self.env(), check=True, capture_output=True)

    def wait_listening(self):
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    return
            time.sleep(0.05)
        raise AssertionError("the dummy app does not listen")

    def release(self, *versions):
        for f, version in zip(MANIFEST, versions):
            (self.rel / f).write_text(f"{version} {f}\n")

    def versions(self):
        return [(self.rel / f).read_text().split()[0] for f in MANIFEST]

    def trouble(self, *names):
        (self.box / "trouble").write_text(" ".join(names))

    def run(self, mode, fail=None, fail_from=1, prefix=(), **options):
        options = {"rel": self.rel, "src": self.src, "commit": self.new, "base": self.old, "work": self.work,
                   "port": self.port, "canary-port": self.canary, "pm2": self.bin / "pm2",
                   "pm2-home": self.pm2_home, "gunicorn": self.box / "gunicorn", "timeout": 2, "settle": 0,
                   **options}
        args = [x for k, v in options.items() for x in (f"--{k}", str(v))]
        env = self.env(FAIL_FROM=str(fail_from))
        if fail:
            _script(self.bin / fail, FLAKY.replace("@NAME@", fail).replace("@BOX@", str(self.box)))
        try:
            return subprocess.run([*prefix, self.src / "conf/tide_stop_first.sh", mode, *args], env=env,
                                  capture_output=True, text=True, timeout=60)
        finally:
            if fail:
                (self.bin / fail).unlink()

    def tide(self):
        """(PM2 status, whether it is serving)."""
        self.pm2("jlist")
        apps = json.loads((self.pm2_home / "state.json").read_text())
        assert apps[0] == self.gateway                  # the other app is never touched
        with socket.socket() as s:
            return apps[1]["status"], s.connect_ex(("127.0.0.1", self.port)) == 0

    def snapshot(self):
        """The PM2 entries with their PIDs, the release, and WORK with its contents."""
        files = {str(p.relative_to(self.box)): (p.read_bytes() if os.access(p, os.R_OK) else None, p.stat().st_mtime_ns)
                 for d in (self.rel, self.work) for p in sorted(d.rglob("*")) if p.is_file()}
        return {"apps": json.loads((self.pm2_home / "state.json").read_text()), "versions": self.versions(),
                "files": files, "dirs": sorted(str(p) for p in self.work.rglob("*") if p.is_dir())}

    def actions(self):
        return [x for x in (self.box / "pm2.log").read_text().splitlines() if x != "jlist"]

    def app_log(self):
        return [(x.split()[0], x.split()[1:]) for x in (self.box / "app.log").read_text().splitlines()]

    def close(self):
        for p in self.procs:
            p.kill()
            p.wait()
        table = subprocess.run(["/bin/ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
        for line in table.splitlines():
            if str(self.box) in line:
                try:
                    os.kill(int(line.split()[0]), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        shutil.rmtree(self.box)


@pytest.fixture
def box():
    sandbox = Sandbox()
    try:
        yield sandbox
    finally:
        sandbox.close()


def _refused(box, r, versions):
    """Refused with nothing changed: no pm2 action, no file, no backup."""
    assert r.returncode != 0 and "OK stop-first" not in r.stdout and "OK recover" not in r.stdout
    assert box.actions() == [] and box.versions() == versions


def _recovers(box, actions=("stop tide", "restart tide")):
    box.trouble()
    (box.box / "pm2.log").write_text("")
    r = box.run("recover")
    assert r.returncode == 0, r.stderr
    assert f"OK recover: tide runs {box.old}" in r.stdout
    assert box.actions() == list(actions)
    assert box.versions() == OLD and box.tide() == ("online", True)
    _never_replaced_while_running(box)


def _never_replaced_while_running(box):
    running = None
    for event, versions in box.app_log():
        if event == "stop":
            assert versions == running
        running = versions if event == "start" else None


# ---------- deploy ----------

def test_deploy_replaces_the_files_while_tide_is_stopped(box):
    r = box.run("deploy")
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith(f"backups of {box.old} in {box.work}/backup")
    assert box.actions() == ["stop tide", "restart tide"]
    assert box.versions() == NEW and box.tide() == ("online", True)
    assert box.app_log() == [("start", OLD), ("stop", OLD), ("start", NEW)]
    assert re.findall(r"^replaced (.*)$", r.stdout, flags=re.M) == MANIFEST
    # A smoke check that fails afterwards leads here, too.
    _recovers(box)
    assert box.app_log()[3:] == [("stop", NEW), ("start", OLD)]


def _changed_manifest_file(box):
    box.release("other", *OLD[1:])


def _changed_other_file(box):
    (box.rel / "src/config.py").write_text("edited\n")


def _missing_file(box):
    (box.rel / "src/query_planner.py").unlink()


def _dirty_checkout(box):
    (box.src / "untracked").write_text("")


def _git_status_fails(box):
    _script(box.bin / "git", '#!/bin/bash\ncase " $* " in *" status "*) exit 128 ;; esac\n'
            f'exec {shutil.which("git")} "$@"\n')


def _other_commit(box):
    box.git("checkout", "-q", "--detach", box.old)
    box.git("checkout", "-q", box.new, "--", "conf/tide_stop_first.sh")


def _work_exists(box):
    box.work.mkdir()


def _canary_listens(box):
    box.procs.append(subprocess.Popen([sys.executable, "-c", "import socket, sys, time; s = socket.socket(); "
                                       "s.bind(('127.0.0.1', int(sys.argv[1]))); s.listen(); print(flush=True); "
                                       "time.sleep(60)", str(box.canary)], stdout=subprocess.PIPE))
    box.procs[-1].stdout.readline()


def _canary_process(box):
    box.procs.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(box.box),
                                       "tide_app:app"]))
    time.sleep(0.2)


def _open_editor(box):
    box.procs.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)",
                                       str(box.rel / "tide_app.py")]))
    time.sleep(0.2)


def _daemon_dead(box):
    box.daemon.kill()
    box.daemon.wait()


def _change_outside_the_manifest(box):
    (box.src / "src/config.py").write_text("changed\n")
    box.git("commit", "-qam", "config")
    box.new = box.git("rev-parse", "HEAD")


def _added_runtime_file(box):
    (box.src / "src/extra.py").write_text("new\n")
    box.git("add", ".")
    box.git("commit", "-qm", "extra")
    box.new = box.git("rev-parse", "HEAD")


@pytest.mark.parametrize("prepare, why", [
    (_changed_manifest_file, "the release is not"),
    (_changed_other_file, "src/config.py is not that of"),
    (_missing_file, "src/query_planner.py is not that of"),
    (_dirty_checkout, "is not clean"),
    (_git_status_fails, "git status failed"),
    (_other_commit, "is at"),
    (_work_exists, "work directory already exists"),
    (_canary_listens, "stop the canary first"),
    (_daemon_dead, "report to the owner"),
    (_change_outside_the_manifest, "does not replace it"),
    (_added_runtime_file, "adds or removes runtime files"),
], ids=lambda x: getattr(x, "__name__", ""))
def test_deploy_refuses_before_it_stops_tide(box, prepare, why):
    prepare(box)
    versions = box.versions()
    r = box.run("deploy")
    assert why in r.stderr
    _refused(box, r, versions)
    assert box.app_log() == [("start", OLD)]


# ---------- other processes when tide is about to be stopped ----------

# pre_stop would kill the calling shell, too, if its command line has the word.
CALLER = ["bash", "-c", '"$@"; exit $?   # @BOX@ tide_app:app', "bash"]


def _caller(box):
    return [x.replace("@BOX@", str(box.box)) for x in CALLER]


def _tool(name, condition, result):
    """A stand-in for a tool that gives `result` where `condition` holds."""
    def prepare(box):
        real = shutil.which(name)
        if name == "ps":
            real = str((box.bin / "ps").rename(box.bin / "real-ps"))
        _script(box.bin / name, f'#!/bin/bash\ncase "$*" in {condition}) {result} ;; esac\nexec {real} "$@"\n')
    prepare.__name__ = f"{name}: {result}"
    return prepare


@pytest.mark.parametrize("prepare, why", [
    (_canary_process, "other tide_app processes run"),
    (_open_editor, "other tide_app processes run"),
    (_caller, "other tide_app processes run"),
    (_tool("ps", "*ppid=*", "exit 1"), "cannot read the process table"),
    (_tool("ps", "*ppid=*", "exit 0"), "cannot read the process table"),
    (_tool("ps", "*ppid=*", "echo 1 0 init; exit 0"), "cannot read the process table"),
    (_tool("awk", "*skip=*", "exit 2"), "cannot read the process table"),
    (_tool("grep", "'-w -- tide_app'", "exit 2"), "cannot read the process table"),
], ids=lambda x: getattr(x, "__name__", ""))
@pytest.mark.parametrize("mode", ["deploy", "recover"])
def test_tide_is_not_stopped_unless_it_is_alone(box, mode, prepare, why):
    if mode == "recover":
        assert box.run("deploy").returncode == 0
        (box.box / "pm2.log").write_text("")
    before = box.snapshot()
    r = box.run(mode, prefix=prepare(box) or ())
    assert why in r.stderr and "tide was not stopped and nothing was changed" in r.stderr
    _refused(box, r, before["versions"])
    assert box.snapshot() == before and box.tide() == ("online", True)


def test_deploy_refuses_a_stopped_tide(box):
    box.pm2("stop", "tide")
    (box.box / "pm2.log").write_text("")
    r = box.run("deploy")
    assert "not online" in r.stderr
    _refused(box, r, OLD)


# ---------- failures after the stop, then recovery ----------

@pytest.mark.parametrize("replaced", range(len(MANIFEST)))
def test_recovery_after_a_partial_replacement(box, replaced):
    r = box.run("deploy", fail="mv", fail_from=replaced + 1)
    assert r.returncode != 0 and "NEXT: tide may be stopped" in r.stderr
    assert box.versions() == NEW[:replaced] + OLD[replaced:]
    assert box.actions() == ["stop tide"] and box.tide() == ("stopped", False)
    _recovers(box, ["restart tide"])


def test_recovery_when_no_backup_was_taken(box):
    r = box.run("deploy", fail="cp")
    assert r.returncode != 0 and box.versions() == OLD and box.tide() == ("stopped", False)
    _recovers(box, ["restart tide"])


@pytest.mark.parametrize("trouble, state", [
    ("new-does-not-boot", ("errored", False)), ("new-does-not-listen", ("online", False)),
    ("new-has-one-worker", ("online", True))])
def test_recovery_when_the_new_version_does_not_start_properly(box, trouble, state):
    box.trouble(trouble)
    r = box.run("deploy")
    assert r.returncode != 0 and "NEXT: tide may be stopped" in r.stderr
    assert box.versions() == NEW and box.tide() == state
    _recovers(box)


def test_a_worker_that_survives_the_stop_blocks_the_replacement(box):
    box.pm2("stop", "tide")
    box.pm2("restart", "tide")
    box.trouble("orphan")
    box.pm2("restart", "tide")                          # this one leaves a worker behind when stopped
    box.wait_listening()
    (box.box / "pm2.log").write_text("")
    r = box.run("deploy")
    assert r.returncode != 0 and "still running" in r.stderr
    assert box.versions() == OLD and box.actions() == ["stop tide"]
    r = box.run("recover")                              # does not start next to it
    assert r.returncode != 0 and "other tide_app:app processes run" in r.stderr
    assert box.actions() == ["stop tide"]


def test_an_interrupted_restore_can_be_repeated(box):
    assert box.run("deploy").returncode == 0
    r = box.run("recover", fail="mv", fail_from=3)
    assert r.returncode != 0 and "report to the owner" in r.stderr
    assert box.versions() == NEW[:-2] + OLD[-2:] and box.tide() == ("stopped", False)     # last file first
    _recovers(box, ["restart tide"])


@pytest.mark.parametrize("fail", ["cp", "mv"])
def test_an_open_editor_does_not_keep_a_stopped_tide_down(box, fail):
    """tide is stopped, with nothing (cp) or two files (mv) replaced."""
    assert box.run("deploy", fail=fail, fail_from=1 if fail == "cp" else 3).returncode != 0
    assert box.tide() == ("stopped", False)
    _open_editor(box)
    r = box.run("recover", prefix=_caller(box))
    assert r.returncode == 0, r.stderr
    assert box.versions() == OLD and box.tide() == ("online", True)


@pytest.mark.parametrize("fail", ["cp", "mv"])
def test_a_leftover_worker_keeps_a_stopped_tide_down(box, fail):
    assert box.run("deploy", fail=fail, fail_from=1 if fail == "cp" else 3).returncode != 0
    _canary_process(box)
    (box.box / "pm2.log").write_text("")
    versions = box.versions()
    r = box.run("recover")
    assert "other tide_app:app processes run" in r.stderr
    _refused(box, r, versions)


def test_recover_leaves_a_healthy_base_alone(box):
    r = box.run("recover")
    assert r.returncode == 0 and "nothing to do" in r.stdout
    assert box.actions() == [] and box.versions() == OLD


# ---------- recovery that must not touch anything ----------

def _backup_damaged(box):
    (box.work / "backup/tide_app.py").write_text("old damaged\n")


def _backup_missing(box):
    (box.work / "backup/tide_app.py").unlink()


def _backup_of_an_older_version(box):       # as the WORK of the v0.3.4 rollout
    for f in MANIFEST:
        (box.work / "backup" / f).write_text(f"ancient {f}\n")


def _record(change):
    """Rewrites WORK/backup.sha256 with change(lines)."""
    def prepare(box):
        record = box.work / "backup.sha256"
        record.write_text("".join(f"{x}\n" for x in change(record.read_text().splitlines())))
    return prepare


def _record_missing(box):
    (box.work / "backup.sha256").unlink()


def _record_unreadable(box):
    (box.work / "backup.sha256").chmod(0)
    if os.access(box.work / "backup.sha256", os.R_OK):
        pytest.skip("runs as root")


def _record_is_a_directory(box):
    _record_missing(box)
    (box.work / "backup.sha256").mkdir()


def _record_and_backup_of_another_version(box):
    text = f"ancient {MANIFEST[-1]}\n"
    (box.work / "backup" / MANIFEST[-1]).write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    _record(lambda lines: lines[:-1] + [f"{digest}  {MANIFEST[-1]}"])(box)


def _backup_unreadable(box):
    (box.work / "backup/tide_app.py").chmod(0)
    if os.access(box.work / "backup/tide_app.py", os.R_OK):
        pytest.skip("runs as root")


ZERO = "0" * 64


@pytest.mark.parametrize("prepare, why", [
    pytest.param(_record_missing, "no backup record", id="missing"),
    pytest.param(_record_unreadable, "cannot read the backup record", id="unreadable"),
    pytest.param(_record_is_a_directory, "no backup record", id="directory"),
    pytest.param(_record(lambda x: []), "backup record is missing", id="empty"),
    pytest.param(_record(lambda x: x[:-1] + [x[-1][:40]]), "malformed line", id="truncated"),
    pytest.param(_record(lambda x: ["checksums"] + x), "malformed line", id="malformed"),
    pytest.param(_record(lambda x: x + x[:1]), "duplicate path", id="duplicate"),
    pytest.param(_record(lambda x: x[1:]), "backup record is missing", id="path missing"),
    pytest.param(_record(lambda x: x + [f"{ZERO}  src/config.py"]), "unexpected path", id="extra path"),
    pytest.param(_record(lambda x: x + [f"{ZERO}  ../src/tide_app.py"]), "unexpected path", id="traversal"),
    pytest.param(_record(lambda x: [ZERO + x[0][64:]] + x[1:]), "does not match its record", id="other hash"),
    pytest.param(_record_and_backup_of_another_version, "not that of", id="consistent but not the base"),
    pytest.param(_backup_unreadable, "missing or unreadable backup", id="backup unreadable"),
])
@pytest.mark.parametrize("state", ["online", "stopped"])
def test_an_unverified_backup_changes_nothing(box, state, prepare, why):
    """Checked before the stop: the new version keeps running with its PID."""
    if state == "online":
        assert box.run("deploy").returncode == 0
    else:
        assert box.run("deploy", fail="mv", fail_from=3).returncode != 0
    (box.box / "pm2.log").write_text("")
    prepare(box)
    before = box.snapshot()
    r = box.run("recover")
    assert why in r.stderr and "nothing was changed" in r.stderr and "report to the owner" in r.stderr
    _refused(box, r, before["versions"])
    assert box.snapshot() == before and box.tide() == (state, state == "online")


def _unknown_replaced_file(box):
    box.release("new", "other", *NEW[2:])


@pytest.mark.parametrize("prepare, why", [
    (_backup_damaged, "the backups are not"), (_backup_missing, "the backups are not"),
    (_backup_of_an_older_version, "the backups are not"), (_unknown_replaced_file, "unknown runtime file"),
    (_changed_other_file, "unknown runtime file"), (_daemon_dead, "report to the owner"),
], ids=lambda x: getattr(x, "__name__", ""))
def test_recover_refuses_what_it_cannot_verify(box, prepare, why):
    assert box.run("deploy").returncode == 0
    (box.box / "pm2.log").write_text("")
    prepare(box)
    versions = box.versions()
    r = box.run("recover")
    assert why in r.stderr and "report" in r.stderr
    _refused(box, r, versions)


@pytest.mark.parametrize("state", ["online", "stopped"])
@pytest.mark.parametrize("later", [["src/model_utils.py", "src/tide_forecast.py", "tide_app.py"], ["src/model_utils.py"]])
def test_the_five_file_script_of_v035_does_not_touch_v036(box, later, state):
    """`old` is v0.3.4. v0.3.5 is deployed by its own script, which replaces five
    files; then v0.3.6 is live (or only its sixth file is left of it)."""
    sixth = "src/model_utils.py"
    script = box.src / "conf/replace_runtime_files.sh"
    assert script.read_text().count(f" {sixth}") == 1
    script.write_text(script.read_text().replace(f" {sixth}", ""))
    (box.src / sixth).write_text(f"old {sixth}\n")
    box.git("commit", "-qam", "v0.3.5")
    v035 = box.git("rev-parse", "HEAD")
    assert box.run("deploy", commit=v035).returncode == 0
    live = ["v036" if f in later else "old" if f == sixth else "new" for f in MANIFEST]
    box.release(*live)
    if state == "stopped":
        box.pm2("stop", "tide")
    (box.box / "pm2.log").write_text("")
    before = box.snapshot()
    _refused(box, box.run("recover", commit=v035), live)
    assert box.snapshot() == before


@pytest.mark.parametrize("mode", ["deploy", "recover"])
def test_a_base_without_the_jsonsrc_fix_is_refused(box, mode):
    r = box.run(mode, base=box.ancient)
    assert "jsonsrc" in r.stderr
    _refused(box, r, OLD)


def test_the_oldest_allowed_base_is_v034():
    text = (ROOT / "conf/tide_stop_first.sh").read_text()
    assert re.findall(r"^SSRF_FIX=(\w+)", text, flags=re.M) == ["680ec33942928dc383dba2a05c2b5866dd323e66"]
