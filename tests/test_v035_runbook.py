"""Runs the v0.3.5 rollout blocks of dev_tpxo10/DEPLOYMENT_VM24.md in a sandbox
with the real replace_runtime_files.sh; the restart, smoke, and HTTP checks are
stubs, and only host paths and the v0.3.4 commit are rewritten."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "dev_tpxo10" / "DEPLOYMENT_VM24.md").read_text()
SECTION = TEXT[TEXT.index("## v0.3.5 rollout"):TEXT.index("## v0.3.4 rollout")]
SETUP, _, DEPLOY, RECOVERY = re.findall(r"^```bash\n(.*?)^```", SECTION, flags=re.S | re.M)
MANIFEST = re.search(r"^MANIFEST=\((.*)\)$", (ROOT / "conf/replace_runtime_files.sh").read_text(), flags=re.M)[1].split()


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


class Sandbox:
    def __init__(self, tmp):
        self.home, self.rel, self.sha = tmp, tmp / "rel", {}
        repo = tmp / "repo"
        for d in (repo / "conf", repo / "src", self.rel):
            d.mkdir(parents=True)
        _git(repo, "init", "-q")
        shutil.copy(ROOT / "conf/replace_runtime_files.sh", repo / "conf")
        for name in ("pm2_restart_check.sh", "https_smoke.sh"):
            (repo / "conf" / name).write_text(f'#!/bin/bash\n[ "{name}" != "$FAIL" ] && echo OK {name}\n')
            (repo / "conf" / name).chmod(0o755)
        for version in ("old", "new"):
            for f in MANIFEST:
                (repo / f).write_text(f"{version} {f}\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", version)
            self.sha[version] = _git(repo, "rev-parse", "HEAD")
        self.src = repo.rename(tmp / f"tide-v035-{self.sha['new']}")
        self.release(*["old"] * len(MANIFEST))

    def release(self, *versions):
        for f, version in zip(MANIFEST, versions):
            (self.rel / f).parent.mkdir(exist_ok=True)
            (self.rel / f).write_text(f"{version} {f}\n")

    def versions(self):
        return [(self.rel / f).read_text().split()[0] for f in MANIFEST]

    def run(self, code, before=""):
        setup = re.sub(r"^OLD_SHA=\S+", f"OLD_SHA={self.sha['old']}", SETUP, flags=re.M)
        script = "\n".join([f"SHA={self.sha['new']}", setup, 'seam_checks() { echo "OK seam_checks $*"; }',
                            before, code])
        script = script.replace("/home/odbadmin/python/tide_tpxo10_atlas_v2", str(self.rel)) \
            .replace("/home/odbadmin/tmp", str(self.home))
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


def test_deploy_then_recovery_returns_to_v034(box):
    r = box.run(DEPLOY + 'echo "exit $?"\n' + RECOVERY)
    assert "OK seam_checks 443" in r.stdout and f"OK runtime_is {box.sha['new']}\nexit 0" in r.stdout, r.stderr
    assert r.returncode == 0 and r.stdout.rstrip().endswith(f"OK runtime_is {box.sha['old']}")
    assert box.versions() == ["old"] * 5


def test_deploy_starts_only_from_v034(box):
    for n in range(5):
        state = ["old"] * 5
        state[n] = "other"
        box.release(*state)
        assert box.run(DEPLOY).returncode != 0
        assert box.versions() == state and not list(box.home.glob("tide-v035-deploy-*"))
    box.release(*["old"] * 5)
    (box.rel / "tide_app.py").unlink()
    assert box.run(DEPLOY).returncode != 0


@pytest.mark.parametrize("fail", ["pm2_restart_check.sh", "https_smoke.sh"])
def test_a_failed_check_stops_the_chain_and_recovery_works(box, fail):
    r = box.run(DEPLOY + 'echo "exit $?"\nunset FAIL\n' + RECOVERY, before=f"export FAIL={fail}")
    assert "exit 1" in r.stdout and "OK seam_checks" not in r.stdout
    assert r.returncode == 0 and box.versions() == ["old"] * 5


def test_recovery_after_a_partial_deploy(box):
    # The adapter is new and the app is not: the state a stopped deploy leaves.
    code = DEPLOY + f'for f in src/tide_forecast.py tide_app.py; do echo "old $f" > "{box.rel}/$f"; done\n'
    r = box.run(code + RECOVERY)
    assert r.returncode == 0, r.stderr
    assert box.versions() == ["old"] * 5


def test_runtime_is_fails_when_the_commit_cannot_be_read(box):
    r = box.run("runtime_is 0123456 && echo ACCEPTED\nruntime_is \"$OLD_SHA\" && echo STILL-OLD")
    assert "ACCEPTED" not in r.stdout and "STILL-OLD" in r.stdout
