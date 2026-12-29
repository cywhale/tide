"""Runs the v0.3.5 rollout blocks of dev_tpxo10/DEPLOYMENT_VM24.md in a sandbox
where tide_stop_first.sh, the smoke script, and the HTTP checks are stubs that
log their arguments. tests/test_tide_stop_first.py covers the real script."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "dev_tpxo10" / "DEPLOYMENT_VM24.md").read_text()
SECTION = TEXT[TEXT.index("## v0.3.5 rollout"):TEXT.index("## v0.3.4 rollout")]
SETUP, _, DEPLOY, RECOVERY = re.findall(r"^```bash\n(.*?)^```", SECTION, flags=re.S | re.M)
STUB = '#!/bin/bash\necho "$(basename "$0") $*" >> "$LOG"\ncase " $FAIL " in *" $(basename "$0") "*) exit 1 ;; esac\n'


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
        self.src = repo.rename(tmp / f"tide-v035-{self.sha}")

    def run(self, code, fail=""):
        self.log.write_text("")
        script = "\n".join([f"SHA={self.sha}", SETUP, 'seam_checks() { echo "seam_checks $*" >> "$LOG"; }', code])
        script = script.replace("/home/odbadmin/tmp", str(self.home))
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=dict(
            os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", LOG=str(self.log), FAIL=fail))
        return r, self.log.read_text().splitlines()


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


def test_deploy_and_recovery_use_the_same_work_and_v034(box):
    r, log = box.run(DEPLOY + RECOVERY)
    assert r.returncode == 0, r.stderr
    assert [x.split()[0] for x in log] == ["tide_stop_first.sh", "https_smoke.sh", "seam_checks",
                                           "tide_stop_first.sh", "https_smoke.sh"]
    deploy, recover = log[0].split()[1:], log[3].split()[1:]
    assert (deploy[0], recover[0]) == ("deploy", "recover") and deploy[1:] == recover[1:]
    options = dict(zip(deploy[1::2], deploy[2::2]))
    assert options["--commit"] == box.sha and options["--src"] == str(box.src)
    assert options["--base"] == "680ec33942928dc383dba2a05c2b5866dd323e66"
    assert options["--work"].startswith(f"{box.home}/tide-v035-deploy-")


@pytest.mark.parametrize("fail, ran", [("tide_stop_first.sh", 1), ("https_smoke.sh", 2)])
def test_a_failure_ends_the_deploy_chain(box, fail, ran):
    r, log = box.run(DEPLOY, fail)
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
    r, log = box.run('source_is "$SHA" && echo ACCEPTED\n' + DEPLOY)
    assert r.returncode != 0 and "ACCEPTED" not in r.stdout and "OK source" not in r.stdout
    assert log == []
