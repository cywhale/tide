"""Runs the v0.3.4 rollout blocks of dev_tpxo10/DEPLOYMENT_VM24.md in a sandbox.

The repository has the three versions as commits and uses the real
replace_runtime_files.sh. The restart and smoke scripts, the HTTP checks, and
Gunicorn are stubs; only host paths and commit hashes are rewritten.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "dev_tpxo10" / "DEPLOYMENT_VM24.md").read_text()
SECTION = TEXT[TEXT.index("## v0.3.4 rollout"):TEXT.index("## Tide Dask-client removal rollout")]
SETUP, HELPERS, CANARY, _, DEPLOY, RECOVERY = re.findall(r"^```bash\n(.*?)^```", SECTION, flags=re.S | re.M)
MANIFEST = ("conf/start_app.sh", "tide_app.py", "src/dask_client_manager.py",
            "src/store_adapter.py", "src/tide_forecast.py",     # these two since v0.3.5
            "src/model_utils.py")                               # since v0.3.6
VERSIONS = ("v0.3.3", "contained", "fixed")


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


class Sandbox:
    def __init__(self, tmp):
        self.home, self.rel = tmp, tmp / "rel"
        repo = tmp / "repo"
        for d in (repo / "conf", repo / "src", self.rel / "data/tpxo10.zarr", tmp / "bin"):
            d.mkdir(parents=True)
        shutil.copy(ROOT / "conf/replace_runtime_files.sh", repo / "conf")
        for name in ("pm2_restart_check.sh", "https_smoke.sh"):
            (repo / "conf" / name).write_text(f"#!/bin/bash\necho OK {name}\n")
            (repo / "conf" / name).chmod(0o755)
        (tmp / "bin/gunicorn").write_text(f'#!/bin/bash\necho "$@" > "{tmp}/gunicorn-args"\n')
        (tmp / "bin/gunicorn").chmod(0o755)
        _git(repo, "init", "-q")
        # As in v0.3.4, only tide_app.py differs between the versions.
        self.sha = {}
        for version in VERSIONS:
            for f in MANIFEST:
                (repo / f).write_text(f"{f}\n" + (f"{version}\n" if f == "tide_app.py" else ""))
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", version)
            self.sha[version] = _git(repo, "rev-parse", "HEAD")
        self.src = tmp / f"tide-v034-{self.sha['fixed']}"
        repo.rename(self.src)
        self.safe_src = tmp / f"tide-v034-contained-{self.sha['contained']}"
        for name in ("key", "chain"):
            (tmp / name).write_text("")
        self.release("v0.3.3")

    def release(self, version, **changes):
        """Put `version` in the release, then overwrite or remove (None) files."""
        for f in MANIFEST:
            (self.rel / f).parent.mkdir(exist_ok=True)
            (self.rel / f).write_text(_git(self.src, "show", f"{self.sha[version]}:{f}") + "\n")
        for f, text in changes.items():
            path = self.rel / {"app": "tide_app.py", "launcher": "conf/start_app.sh"}[f]
            path.unlink() if text is None else path.write_text(text)

    def snapshot(self):
        return {f: (self.rel / f).read_text() if (self.rel / f).exists() else None for f in MANIFEST}

    def run(self, code, before=""):
        setup = re.sub(r"^SAFE_SHA=.*$", f"SAFE_SHA={self.sha['contained']}", SETUP, flags=re.M)
        setup = re.sub(r"^OLD_SHA=\S+", f"OLD_SHA={self.sha['v0.3.3']}", setup, flags=re.M)
        script = "\n".join([f"SHA={self.sha['fixed']}", setup, HELPERS,
                            'const_checks() { echo "OK const_checks $*"; }',
                            f'LE_PRIVKEY="{self.home}/key" LE_FULLCHAIN="{self.home}/chain"', before, code])
        for host, local in (("/home/odbadmin/python/tide_tpxo10_atlas_v2", self.rel),
                            ("/home/odbadmin/.pyenv/versions/py311/bin", self.home / "bin"),
                            ("/home/odbadmin/tmp", self.home)):
            script = script.replace(host, str(local))
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


@pytest.fixture
def box(tmp_path):
    return Sandbox(tmp_path)


def _states(box, *expected, before=""):
    """The expectations that runtime_state accepts, called from an && list."""
    code = "\n".join(f"runtime_state {e} && echo ACCEPTED {e}" for e in expected)
    return re.findall(r"^ACCEPTED (\S+)$", box.run(code, before).stdout, flags=re.M)


@pytest.mark.parametrize("version", VERSIONS)
def test_runtime_state_accepts_only_the_deployed_version(box, version):
    box.release(version)
    assert _states(box, *VERSIONS, "known", "", "newest") == [v for v in VERSIONS if v == version] + ["known"]


def test_runtime_state_checks_every_manifest_file(box):
    box.release("fixed", launcher="changed\n")
    assert _states(box, *VERSIONS, "known") == []
    box.release("fixed", app=None)
    assert _states(box, *VERSIONS, "known") == []


@pytest.mark.parametrize("stub", [
    "sha256sum() { return 1; }",
    "sha256sum() { cat > /dev/null; }",                             # succeeds, prints nothing
    "sha256sum() { cat > /dev/null; echo 'not-a-hash  -'; }",
    "sha256sum() { command sha256sum; return 1; }",                 # right output, but failed
    'git() { case " $* " in *" show "*) return 1 ;; esac; command git "$@"; }',
    'git() { command git "$@"; case " $* " in *" show "*) return 1 ;; esac; }',
    "cat() { return 1; }",
])
def test_runtime_state_fails_when_a_hash_cannot_be_computed(box, stub):
    assert _states(box, *VERSIONS, "known", before=stub) == []


def test_sha256_of_fails_with_its_command(box):
    r = box.run("sha256_of echo ok && echo FIRST\nsha256_of false && echo SECOND")
    assert "FIRST" in r.stdout and "SECOND" not in r.stdout


def test_deploy_ends_on_the_fixed_version(box):
    r = box.run(DEPLOY)
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("OK runtime_state: fixed")
    assert "OK const_checks 443 fixed" in r.stdout
    assert _states(box, "fixed") == ["fixed"]


@pytest.mark.parametrize("version, changes", [("contained", {}), ("v0.3.3", {"app": "damaged\n"})])
def test_deploy_starts_only_from_v033(box, version, changes):
    box.release(version, **changes)
    before = box.snapshot()
    assert box.run(DEPLOY).returncode != 0
    assert box.snapshot() == before
    assert not list(box.home.glob("tide-v034-deploy-*"))


@pytest.mark.parametrize("version", ["fixed", "v0.3.3"])       # v0.3.3: deploy stopped part way
def test_recovery_deploys_the_contained_version(box, version):
    box.release(version)
    r = box.run(RECOVERY)
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("OK runtime_state: contained")
    assert _states(box, *VERSIONS) == ["contained"]


@pytest.mark.parametrize("changes, stub", [
    ({"app": "damaged\n"}, ""), ({"app": None}, ""), ({}, "sha256sum() { return 1; }")])
def test_recovery_changes_nothing_when_the_state_is_not_known(box, changes, stub):
    box.release("fixed", **changes)
    before = box.snapshot()
    assert box.run(RECOVERY, before=stub).returncode != 0
    assert box.snapshot() == before
    assert not list(box.home.glob("tide-v034-contained-????????T??????"))


@pytest.mark.parametrize("version", ["contained", "fixed"])
def test_canary_runs_the_checkout_of_its_version(box, version):
    started = f'for _ in $(seq 100); do [ -s "{box.home}/gunicorn-args" ] && break; sleep 0.1; done'
    r = box.run(CANARY + started, before=f"VERSION={version}")
    assert "canary PID" in r.stdout, r.stderr
    src = box.src if version == "fixed" else box.safe_src
    assert f"--chdir {src.resolve()} " in (box.home / "gunicorn-args").read_text()


@pytest.mark.parametrize("before, why", [
    ("VERSION=", "set VERSION"), ("VERSION=v0.3.3", "set VERSION"),
    ("VERSION=fixed SRC=$SAFE_SRC", "not "),                        # wrong checkout for the version
    ('VERSION=fixed; echo x >> "$SRC/tide_app.py"', "changed tracked files"),
    ("VERSION=fixed SRC=$REL", "production release"),
    ("VERSION=fixed SRC=$REL/data", "production release"),
    ("VERSION=fixed LE_PRIVKEY=", "absolute"), ("VERSION=fixed LE_FULLCHAIN=chain", "absolute"),
    ("VERSION=fixed LE_PRIVKEY=/nonexistent", "not readable"),
])
def test_canary_refuses_an_unverified_source_or_certificate(box, before, why):
    r = box.run(CANARY, before=before)
    assert "canary PID" not in r.stdout and why in r.stderr
    assert not (box.home / "gunicorn-args").exists()
