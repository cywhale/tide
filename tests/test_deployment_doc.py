"""Mechanical checks on the VM24 runbook (dev_tpxo10/DEPLOYMENT_VM24.md).

These pin the commands that were validated on VM24 (2026-10-27): shell blocks
must parse, production smoke comparisons go through the public 443 frontend
(the internal 8040 listener serves an expired certificate), TLS verification
is never disabled, and PM2 dummy configs under /home/odbadmin/tmp are .cjs
(that tree is in ES module scope).
"""
import hashlib
import os
import re
import shutil
import subprocess
import textwrap
import time
from pathlib import Path

import pytest

DOC = Path(__file__).resolve().parents[1] / "dev_tpxo10" / "DEPLOYMENT_VM24.md"
TEXT = DOC.read_text()
BLOCKS = [textwrap.dedent(body) for _, body in
          re.findall(r"^( *)```bash\n(.*?)^\1```", TEXT, flags=re.S | re.M)]


def _commands(block: str):
    """Shell commands with backslash continuations joined."""
    return [c.strip() for c in block.replace("\\\n", " ").splitlines() if c.strip()]


ALL_COMMANDS = [c for b in BLOCKS for c in _commands(b)]


def test_runbook_has_shell_blocks():
    assert len(BLOCKS) >= 8


@pytest.mark.parametrize("i", range(len(BLOCKS)))
def test_shell_blocks_parse(i, tmp_path):
    script = tmp_path / f"block{i}.sh"
    script.write_text(BLOCKS[i])
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_smoke_invocations_compare_through_443():
    smoke = [c for c in ALL_COMMANDS
             if ("https_smoke.sh" in c or '"$SMOKE"' in c) and "--mode" in c]
    assert len(smoke) >= 3          # TPXO10 canary, TPXO9 canary, post-deploy
    for c in smoke:
        assert "--prod-port 443" in c, c
        assert "--prod-port 8040" not in c, c


def test_no_tls_verification_bypass_in_commands():
    for c in ALL_COMMANDS:
        if re.search(r"\bcurl\b", c):
            assert not re.search(r"(^|\s)(-k|--insecure)(\s|$)", c), c


def test_no_angle_bracket_placeholders_in_commands():
    # `<name>` pasted into a shell is a redirection, not a placeholder.
    for c in ALL_COMMANDS:
        assert not re.search(r"<[A-Za-z][\w.-]*>", c), c


CANARY = [b for b in BLOCKS if "gunicorn tide_app:app" in b
          and "export DASK_SCHEDULER_ADDRESS" in b]
DASK_REMOVAL_CANARY = [b for b in BLOCKS if "gunicorn tide_app:app" in b
                       and "unset DASK_SCHEDULER_ADDRESS" in b]


def test_canary_start_is_a_runnable_block():
    assert len(CANARY) == 1
    block = CANARY[0]
    c = [c for c in _commands(block) if "gunicorn tide_app:app" in c][0]
    assert '--keyfile "$LE_PRIVKEY" --certfile "$LE_FULLCHAIN"' in c, c
    assert '--chdir "$CHECKOUT"' in c, c
    assert "-b 127.0.0.1:8041" in c, c
    assert "--reload" not in c, c
    # Fail-closed preamble, scoped to a subshell so the operator's shell
    # keeps its own options and gets none of the exports.
    assert block.startswith("CANARY_PID=$(\n  set -euo pipefail\n"), block
    for needle in ('"${SHA:?', '"${LE_PRIVKEY:?', '"${LE_FULLCHAIN:?',
                   'cd "$CHECKOUT"', "git rev-parse HEAD",
                   '[[ $head == "$SHA"* ]]', "git diff --quiet HEAD --"):
        assert needle in block, needle
        assert block.index(needle) < block.index("gunicorn tide_app:app")


def test_dask_removal_canary_does_not_inherit_or_configure_dask():
    assert len(DASK_REMOVAL_CANARY) == 1
    block = DASK_REMOVAL_CANARY[0]
    assert block.startswith("CANARY_PID=$(\n  set -euo pipefail\n")
    assert "unset DASK_SCHEDULER_ADDRESS" in block
    for key in ("DASK_SCHEDULER_ADDRESS", "DASK_TLS_CA_FILE",
                "DASK_TLS_CLIENT_CERT", "DASK_TLS_CLIENT_KEY",
                "TIDE_DASK_DISABLE"):
        assert key in block, key
        assert block.index(key) < block.index("gunicorn tide_app:app")
    assert "export DASK_" not in block
    assert "--reload" not in block
    assert "--chdir \"$CHECKOUT\"" in block
    assert "-b 127.0.0.1:8041" in block


@pytest.fixture
def canary_sandbox(tmp_path):
    """The canary block with host paths moved into tmp_path and a stub
    Gunicorn that records its cwd and argv; returns (run, sha, repo,
    marker)."""
    home = tmp_path / "home"
    tls = home / "tls"
    for f in ("certs/ca.crt", "certs/tide-client.crt",
              "private/tide-client.key"):
        (tls / f).parent.mkdir(parents=True, exist_ok=True)
        (tls / f).write_text("x")
    (home / "store").mkdir()
    for f in ("le-key", "le-chain"):
        (home / f).write_text("x")
    marker = tmp_path / "gunicorn-called"
    stub = home / "gunicorn"
    stub.write_text(f'#!/bin/bash\necho "$PWD $*" > "{marker}"\n')
    stub.chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(git + ["init", "-q", str(repo)], check=True)
    (repo / "tide_app.py").write_text("")
    subprocess.run(git + ["-C", str(repo), "add", "."], check=True)
    subprocess.run(git + ["-C", str(repo), "commit", "-qm", "c"], check=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                         check=True, capture_output=True, text=True
                         ).stdout.strip()
    (home / "tmp").mkdir()
    (home / "tmp" / f"tide-v0.3.2-{sha[:12]}").symlink_to(repo)
    script = CANARY[0]
    for old, new in (
            ("/home/odbadmin/.config/dask/tls", str(tls)),
            ("/home/odbadmin/python/tide_tpxo10_atlas_v2/data/tpxo10.zarr",
             str(home / "store")),
            ("/home/odbadmin/.pyenv/versions/py311/bin/gunicorn", str(stub)),
            ("/home/odbadmin/tmp", str(home / "tmp"))):
        assert old in script, old
        script = script.replace(old, new)

    def run(**env):
        base = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path),
                "SHA": sha[:12], "LE_PRIVKEY": str(home / "le-key"),
                "LE_FULLCHAIN": str(home / "le-chain")}
        base.update(env)
        base = {k: v for k, v in base.items() if v is not None}
        return subprocess.run(["bash", "-c", script], env=base,
                              capture_output=True, text=True,
                              cwd=tmp_path)
    return run, sha, repo, marker


def test_canary_block_starts_only_from_the_expected_checkout(canary_sandbox):
    run, sha, repo, marker = canary_sandbox
    r = run()
    assert r.returncode == 0, r.stderr
    assert "canary PID" in r.stdout
    # The stub runs in the background of the block's subshell; give it time.
    for _ in range(50):
        if marker.exists() and marker.read_text().endswith("\n"):
            break
        time.sleep(0.1)
    cwd, args = marker.read_text().split(" ", 1)
    assert Path(cwd).resolve() == repo.resolve()
    argv = args.split()
    assert Path(argv[argv.index("--chdir") + 1]).resolve() == repo.resolve()
    assert "-b 127.0.0.1:8041" in args


@pytest.mark.parametrize("env, why", [
    ({"SHA": None}, "SHA"),
    ({"SHA": ""}, "SHA"),
    ({"SHA": "not-hex"}, "hex"),
    ({"SHA": "abcdef1"}, "tide-v0.3.2-abcdef1"),   # no checkout: cd fails
    ({"LE_PRIVKEY": None}, "LE_PRIVKEY"),
    ({"LE_FULLCHAIN": "/nonexistent"}, "not readable"),
])
def test_canary_block_fails_closed(canary_sandbox, env, why):
    run, _, _, marker = canary_sandbox
    r = run(**env)
    assert r.returncode != 0
    assert why in r.stderr
    assert not marker.exists()


def test_canary_block_refuses_wrong_head_or_dirty_checkout(canary_sandbox):
    run, sha, repo, marker = canary_sandbox
    (repo / "tide_app.py").write_text("changed")
    r = run()
    assert r.returncode != 0 and "tracked changes" in r.stderr
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["commit", "-qam", "d"], check=True)
    r = run()
    assert r.returncode != 0 and "not " + sha[:12] in r.stderr
    assert not marker.exists()


def test_pm2_dummy_config_is_cjs():
    assert "envprobe.config.cjs" in TEXT
    assert not re.search(r"envprobe\.config\.js\b", TEXT)


def test_rollback_status_keeps_production_caveat():
    status = re.search(r"^## Rollback\n\nStatus: (.*?)\n\n", TEXT,
                       flags=re.S | re.M)
    assert status, "Rollback section must open with a Status line"
    line = " ".join(status.group(1).split())
    if "components validated" in line:
        assert "production rollback not exercised" in line, line


def test_canary_does_not_use_expired_release_certificate():
    assert "<release>/conf/privkey.pem" not in TEXT
    assert "<release>/conf/fullchain.pem" not in TEXT


# --- Py311 Zarr alignment chains ---------------------------------------------

ALIGN_SCRIPT = DOC.parents[1] / "conf" / "py311_zarr_align.sh"
STUB_STEP = '#!/bin/bash\necho "$(basename "$0") $*" >> "$STEPS_LOG"\n'
# py311_zarr_state.sh stand-in: the fake py311's zarr version decides the
# state; ZSTATE_UNKNOWN forces STATE unknown.
FAKE_ZSTATE = r'''#!/bin/bash
echo "zstate $*" >> "$STEPS_LOG"
expect=""
while [ $# -gt 0 ]; do case "$1" in --expect) expect=$2; shift 2 ;; *) shift ;; esac; done
[ -z "$ZSTATE_UNKNOWN" ] || { echo "STATE unknown"; exit 1; }
case "$(cat "$FAKE_PY/zarr")" in 2.18.6) s=before ;; 2.18.7) s=after ;; *) s=unknown ;; esac
echo "STATE $s"
[ "$s" != unknown ] && { [ -z "$expect" ] || [ "$s" = "$expect" ]; }
'''


def _align_block(mode):
    blocks = [b for b in BLOCKS if f'"$ALIGN" {mode} --dir "$D"' in b]
    assert len(blocks) == 1, mode
    return blocks[0]


MHW_LAUNCHER = "/home/odbadmin/proj/marineheatwave/API/conf/start_app.sh"


def _chain(block):
    cmds = _commands(block)
    assert len(cmds) == 1, cmds                # one && chain, nothing after it
    return [" ".join(s.split()) for s in cmds[0].split("&&")]


def test_align_blocks_require_a_known_state_before_anything_starts():
    assert len([b for b in BLOCKS if '"$ALIGN" prepare --dir "$D"' in b]) == 1
    assert _chain(_align_block("apply")) == [
        "root_quiescent", '"$ALIGN" apply --dir "$D"', '"$ZSTATE" --dir "$D" --expect after']
    assert _chain(_align_block("rollback")) == [
        "stop_services", '"$ALIGN" rollback --dir "$D"',
        '"$ZSTATE" --dir "$D" --expect before',
        'start_services "$D-rollback-smoke" "$D-mhw-rollback"']
    # The normal start is its own step, after the apply block succeeded.
    assert 'start_services "$D-smoke" "$D-mhw-after"' in ALL_COMMANDS
    assert "stop_services" in ALL_COMMANDS
    zarr = TEXT[TEXT.index("## Py311 Zarr alignment"):TEXT.index("## Operational Notes")]
    cmds = [c for b in re.findall(r"^ *```bash\n(.*?)^ *```", zarr, flags=re.S | re.M)
            for c in _commands(textwrap.dedent(b)) if not c.startswith("#")]
    assert cmds
    assert not any("--update-env" in c or re.search(r"\bpm2 (start|stop|restart)\b", c)
                   for c in cmds)


def test_run_sheet_reuses_the_prepared_directory():
    sets = [c for c in ALL_COMMANDS if c.startswith("D=")]
    assert "D=/home/odbadmin/tmp/zarr-align-20261028T103416" in sets
    # The only other D= is the prepare block for a new attempt.
    assert len(sets) == 2, sets


@pytest.fixture
def align_chain(tmp_path):
    from test_ops_scripts import FAKE_PY
    state = tmp_path / "fakepy"
    state.mkdir()
    (state / "zarr").write_text("2.18.6\n")
    py = state / "python"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    wrapper = tmp_path / "align"
    wrapper.write_text(f'#!/bin/bash\nexec bash "{ALIGN_SCRIPT}" "$@" --python "{py}"\n')
    wrapper.chmod(0o755)
    src = tmp_path / "src"
    for name in ("pm2_restart_check.sh", "https_smoke.sh"):
        p = src / "conf" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(STUB_STEP)
        p.chmod(0o755)
    log = tmp_path / "steps.log"
    d = tmp_path / "zarr-align-x"
    zstate = tmp_path / "zstate"
    zstate.write_text(FAKE_ZSTATE)
    zstate.chmod(0o755)

    # The run sheet defines mhw_check and the service helpers in earlier
    # blocks of the same shell; here they only record that they ran.
    mhw_stub = ('mhw_check() { echo "mhw_check $*" >> "$STEPS_LOG"; }\n'
                'stop_services() { echo "stop_services" >> "$STEPS_LOG"; }\n'
                'start_services() { echo "start_services $*" >> "$STEPS_LOG"; }\n'
                'root_quiescent() { [ -z "${ROOT_FAIL:-}" ]; }\n')

    def run(block, fail="", check="conflicts", dirpath=d, zstate_unknown="", root_fail=""):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SRC": str(src),
               "ALIGN": str(wrapper), "D": str(dirpath), "FAKE_PY": str(state),
               "FAKE_FAIL": fail, "FAKE_CHECK": check, "STEPS_LOG": str(log),
               "ZSTATE": str(zstate), "ZSTATE_UNKNOWN": zstate_unknown,
               "ROOT_FAIL": root_fail}
        return subprocess.run(["bash", "-c", mhw_stub + block], env=env,
                              cwd=tmp_path, capture_output=True, text=True,
                              timeout=60)

    r = run('"$ALIGN" prepare --dir "$D"')
    assert r.returncode == 0, r.stderr
    return run, log, state


def _steps(log):
    return log.read_text().splitlines() if log.exists() else []


@pytest.mark.parametrize("fail", ["install", "install-numpy"])
def test_align_apply_chain_stops_before_restart_and_smoke(align_chain, fail):
    run, log, _ = align_chain
    r = run(_align_block("apply"), fail)
    assert r.returncode != 0
    assert _steps(log) == []                     # no restart, no smoke


def test_align_apply_chain_stops_when_verification_freeze_fails(align_chain):
    run, log, state = align_chain
    fake = (state / "python").read_text()
    fake = fake.replace('echo "$v" > "$S/zarr"; echo "Successfully',
                        'echo "$v" > "$S/zarr"; touch "$S/after"; echo "Successfully')
    fake = fake.replace("  freeze)\n", '  freeze)\n    [ -e "$S/after" ] && exit 1\n')
    (state / "python").write_text(fake)
    r = run(_align_block("apply"))
    assert r.returncode != 0 and _steps(log) == []


def test_align_apply_then_rollback_chains(align_chain):
    run, log, state = align_chain
    r = run(_align_block("apply"))
    assert r.returncode == 0, r.stderr
    assert _steps(log) == ["zstate --dir {} --expect after".format(log.parent / "zarr-align-x")]
    assert (state / "zarr").read_text().strip() == "2.18.7"

    log.unlink()
    r = run(_align_block("rollback"), "install")  # failed rollback: nothing starts
    assert r.returncode != 0 and _steps(log) == ["stop_services"]
    log.unlink()
    r = run(_align_block("rollback"))
    assert r.returncode == 0, r.stderr
    steps = _steps(log)
    assert [s.split()[0] for s in steps] == ["stop_services", "zstate", "start_services"]
    assert steps[1].endswith("--expect before")
    assert (state / "zarr").read_text().strip() == "2.18.6"


def test_rollback_chain_starts_nothing_when_the_state_is_unknown(align_chain):
    run, log, _ = align_chain
    assert run(_align_block("apply")).returncode == 0
    log.unlink()
    r = run(_align_block("rollback"), zstate_unknown="1")
    assert r.returncode != 0
    assert [s.split()[0] for s in _steps(log)] == ["stop_services", "zstate"]


@pytest.mark.parametrize("check", ["traceback-stdout", "traceback-stderr",
                                   "unknown", "empty"])
def test_align_chains_stop_when_pip_check_is_not_recognised(align_chain, check):
    run, log, state = align_chain
    r = run(_align_block("apply"), check=check)     # pip check after install
    assert r.returncode != 0 and _steps(log) == []
    assert (state / "zarr").read_text().strip() == "2.18.7"
    r = run(_align_block("rollback"), check=check)
    assert r.returncode != 0 and _steps(log) == ["stop_services"]   # nothing starts


@pytest.mark.parametrize("check", ["traceback-stdout", "unknown", "warning"])
def test_align_chain_stops_when_pip_check_is_broken_throughout(
        align_chain, tmp_path, check):
    # Regression: a pip check that fails the same way in prepare and apply
    # was recorded twice, compared equal, and let restart and smoke run.
    run, log, state = align_chain
    d2 = tmp_path / "zarr-align-broken-check"
    r = run('"$ALIGN" prepare --dir "$D"', check=check, dirpath=d2)
    assert r.returncode != 0
    r = run(_align_block("apply"), check=check, dirpath=d2)
    assert r.returncode != 0 and _steps(log) == []
    assert (state / "zarr").read_text().strip() == "2.18.6"   # never installed


# --- Run sheet: preflight A ---------------------------------------------------

def _block_with(needle):
    blocks = [b for b in BLOCKS if needle in b]
    assert len(blocks) == 1, needle
    return blocks[0]


PREFLIGHT_A = _block_with("OK preflight A")
PINNED = {"2.18.7": "ac3dc4033e9ae4e9d7b5e27c97ea3eaf1003cc0a07f010bd83d5134bf8c4b223",
          "2.18.6": "a5334311fae8859870d78561ebb6bd0ab01accc392a6cf4dcaa25d83b4a2f22c"}


def test_preflight_a_pins_the_aligner_hashes():
    script = ALIGN_SCRIPT.read_text()
    assert f"HASH_TO={PINNED['2.18.7']}" in script
    assert f"HASH_FROM={PINNED['2.18.6']}" in script
    for v, h in PINNED.items():
        assert f"{h}  wheels/zarr-{v}-py3-none-any.whl" in PREFLIGHT_A


@pytest.fixture
def preflight_a(align_chain, tmp_path):
    """Preflight A against the fake py311 and the prepared directory of
    align_chain. The fake wheels are empty files, so the pinned hashes are
    swapped for the empty file's."""
    import hashlib
    import shutil
    _, _, state = align_chain
    d = tmp_path / "zarr-align-x"
    empty = hashlib.sha256(b"").hexdigest()
    block = PREFLIGHT_A.replace("/home/odbadmin/.pyenv/versions/py311/bin/python",
                                str(state / "python"))
    for h in PINNED.values():
        block = block.replace(h, empty)
    sha = Path(shutil.which("sha256sum")).parent   # /sbin on macOS

    def run():
        env = {"PATH": f"/usr/bin:/bin:{sha}", "HOME": str(tmp_path),
               "D": str(d), "FAKE_PY": str(state), "FAKE_FAIL": "",
               "TMPDIR": str(tmp_path)}
        return subprocess.run(["bash", "-c", block], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=60)
    return run, d, state


def test_preflight_a_passes_on_the_prepared_state(preflight_a):
    run, d, _ = preflight_a
    r = run()
    assert r.returncode == 0, r.stderr
    assert "OK preflight A" in r.stdout


@pytest.mark.parametrize("change, why", [
    ("numpy", "py311 changed since prepare"),
    ("zarr", "zarr does not import as 2.18.6"),
    ("applied", "already used for apply"),
    ("unprepared", "no prepared marker"),
    ("wheel", "does not match its pinned hash"),
])
def test_preflight_a_refuses_drift(preflight_a, change, why):
    run, d, state = preflight_a
    if change == "numpy":
        (state / "numpy").write_text("2.3.4\n")
    elif change == "zarr":
        (state / "zarr").write_text("2.18.7\n")
    elif change == "applied":
        (d / "applied").write_text("")
    elif change == "unprepared":
        (d / "prepared").unlink()
    else:
        (d / "wheels" / "zarr-2.18.7-py3-none-any.whl").write_text("x")
    r = run()
    assert r.returncode != 0
    assert why in r.stderr and "do not apply" in r.stderr
    assert "OK preflight A" not in r.stdout


# --- Run sheet: MHW checks ----------------------------------------------------

MHW_BLOCK = _block_with("mhw_check() {")
PY311 = "/home/odbadmin/.pyenv/versions/py311/bin"
POINT = (b'[{"lon":135.125,"lat":15.125,"date":"2024-01-01","level":1},'
         b'{"lon":135.125,"lat":15.125,"date":"2024-02-01","level":0},'
         b'{"lon":135.125,"lat":15.125,"date":"2024-03-01","level":0}]')
RESPONSES = {
    "/api/swagger/mhw/openapi.json": (
        "200 application/json",
        b'{"openapi":"3.1.0","paths":{"/api/mhw":{},"/api/mhw/csv":{}}}'),
    "/api/swagger/mhw": (
        "200 text/html; charset=utf-8",
        b"<html>url: '/api/swagger/mhw/openapi.json'</html>"),
    "/api/mhw?lon0=135&lat0=15&start=2024-01-01&end=2024-03-01": (
        "200 application/json", POINT),
    "/api/mhw": (
        "422 application/json",
        b'{"detail":[{"loc":["query","lon0"]},{"loc":["query","lat0"]}]}'),
}
FAKE_CURL = r'''#!/bin/bash
# Fake curl: -o FILE, -w ignored (prints "STATUS TYPE"), URL last.
while [ $# -gt 1 ]; do
  case "$1" in -o) out=$2; shift 2 ;; -w|--proto|--max-time) shift 2 ;; *) shift ;; esac
done
url=$1
echo "$url" >> "$FAKE_WEB/requests"
case "$url" in https://eco.odb.ntu.edu.tw/*) ;; *) exit 6 ;; esac
key=$(printf '%s' "${url#https://eco.odb.ntu.edu.tw}" | shasum | cut -c1-12)
cp "$FAKE_WEB/$key.body" "$out"
cat "$FAKE_WEB/$key.status"
'''
FAKE_SS = '#!/bin/bash\ncat "$FAKE_WEB/ss"\n'
FAKE_PS = r'''#!/bin/bash
# Fake ps: -o ppid= -p PID or -o args= -p PID, from "PID PPID ARGS" lines.
field=$2; pid=$4
line=$(grep "^$pid " "$FAKE_WEB/ps") || exit 1
case "$field" in
  ppid=) echo "$line" | cut -d' ' -f2 ;;
  args=) echo "$line" | cut -d' ' -f3- ;;
esac
'''


@pytest.fixture
def mhw(tmp_path):
    import hashlib
    import shutil
    import sys
    web = tmp_path / "web"
    web.mkdir()
    for path, (status, body) in RESPONSES.items():
        key = hashlib.sha1(path.encode()).hexdigest()[:12]
        (web / f"{key}.status").write_text(status)
        (web / f"{key}.body").write_bytes(body)
    (web / "ss").write_text(
        'LISTEN 0 2048 127.0.0.1:8030 0.0.0.0:* users:(("gunicorn",pid=12,fd=6),'
        '("gunicorn",pid=11,fd=6),("gunicorn",pid=10,fd=6))\n')
    gunicorn = f"{PY311}/python3.11 {PY311}/gunicorn mhw_app:app -w 2 --reload"
    (web / "ps").write_text(
        f"9 1 bash {MHW_LAUNCHER}\n10 9 {gunicorn}\n"
        f"11 10 {gunicorn}\n12 10 {gunicorn}\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("curl", FAKE_CURL), ("ss", FAKE_SS), ("ps", FAKE_PS)):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    (bin_ / "python3").symlink_to(sys.executable)
    (bin_ / "shasum").symlink_to(shutil.which("shasum"))

    def run(call):
        env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(tmp_path),
               "FAKE_WEB": str(web)}
        return subprocess.run(["bash", "-c", MHW_BLOCK + "\n" + call], env=env,
                              cwd=tmp_path, capture_output=True, text=True,
                              timeout=60)
    return run, web, tmp_path


def test_mhw_check_passes_and_compares_with_the_baseline(mhw):
    run, web, tmp = mhw
    r = run(f'mhw_check "{tmp}/before"')
    assert r.returncode == 0, r.stderr
    assert "OK mhw process: master 10 " in r.stdout
    assert (tmp / "before" / "point.json").read_bytes() == POINT
    r = run(f'mhw_check "{tmp}/after" "{tmp}/before"')
    assert r.returncode == 0, r.stderr
    assert "point query identical" in r.stdout
    r = run(f'mhw_check "{tmp}/after" "{tmp}/before"')   # never overwrites
    assert r.returncode != 0 and "PASS" not in r.stdout
    # Also inside an && list, where bash ignores set -e in the function.
    r = run(f'true && mhw_check "{tmp}/after" "{tmp}/before" && echo NEXT')
    assert r.returncode != 0 and "already exists" in r.stderr
    assert "PASS" not in r.stdout and "NEXT" not in r.stdout


def test_mhw_check_only_sends_reads_to_the_public_frontend(mhw):
    run, web, tmp = mhw
    assert run(f'mhw_check "{tmp}/out"').returncode == 0
    sent = (web / "requests").read_text().splitlines()
    assert sent == ["https://eco.odb.ntu.edu.tw" + p for p in RESPONSES]
    for c in _commands(MHW_BLOCK):
        if re.search(r"\bcurl\b", c):
            assert not re.search(r"\s(-X|--request|-d|--data\S*|-F|--form|-T|-L)\s", c), c
    assert "/api/mhw/csv?" not in MHW_BLOCK and "/api/mhw/plot" not in MHW_BLOCK
    code = [c for c in _commands(MHW_BLOCK) if not c.startswith("#")]
    assert not [c for c in code if "pm2" in c]


def _rewrite(web, path, status=None, body=None):
    import hashlib
    key = hashlib.sha1(path.encode()).hexdigest()[:12]
    if status is not None:
        (web / f"{key}.status").write_text(status)
    if body is not None:
        (web / f"{key}.body").write_bytes(body)


POINT_PATH = "/api/mhw?lon0=135&lat0=15&start=2024-01-01&end=2024-03-01"


@pytest.mark.parametrize("breakage, why", [
    (lambda w: _rewrite(w, POINT_PATH, status="500 application/json"), "gave '500"),
    (lambda w: _rewrite(w, "/api/mhw", status="200 application/json"), "gave '200"),
    (lambda w: _rewrite(w, "/api/swagger/mhw", status="200 text/plain"), "gave '200"),
    (lambda w: _rewrite(w, POINT_PATH, body=b"[]"), "lacks an expected feature"),
    (lambda w: _rewrite(w, "/api/swagger/mhw/openapi.json",
                        body=b'{"paths":{"/api/mhw":{}}}'), "lacks an expected feature"),
])
def test_mhw_http_check_fails_on_unexpected_responses(mhw, breakage, why):
    run, web, tmp = mhw
    breakage(web)
    r = run(f'mhw_check "{tmp}/out"')
    assert r.returncode != 0 and why in r.stderr, r.stderr
    assert "PASS" not in r.stdout


def test_mhw_http_check_fails_when_the_point_query_changes(mhw):
    run, web, tmp = mhw
    assert run(f'mhw_check "{tmp}/before"').returncode == 0
    _rewrite(web, POINT_PATH, body=POINT.replace(b'"level":1', b'"level":2'))
    r = run(f'mhw_check "{tmp}/after" "{tmp}/before"')
    assert r.returncode != 0 and "differs from" in r.stderr
    assert "PASS" not in r.stdout


@pytest.mark.parametrize("ps, ss, why", [
    # Gunicorn from another interpreter under the launcher.
    (f"9 1 bash {MHW_LAUNCHER}\n10 9 /usr/bin/python3 /usr/bin/gunicorn mhw_app:app\n",
     None, "not the py311 Gunicorn"),
    # The listener's parent is not the MHW launcher.
    (f"9 1 bash /tmp/other.sh\n10 9 {PY311}/python3.11 {PY311}/gunicorn mhw_app:app\n",
     None, "no 8030 listener under the MHW launcher"),
    # Nothing listens on 8030.
    (None, "", "no 8030 listener under the MHW launcher"),
    # Two listening masters under the launcher: ambiguous, refuse.
    (f"9 1 bash {MHW_LAUNCHER}\n10 9 {PY311}/python3.11 {PY311}/gunicorn mhw_app:app\n"
     f"13 9 {PY311}/python3.11 {PY311}/gunicorn mhw_app:app\n",
     'users:(("gunicorn",pid=10,fd=6),("gunicorn",pid=13,fd=6))\n',
     "two 8030 masters"),
])
def test_mhw_proc_check_fails_on_the_wrong_process(mhw, ps, ss, why):
    run, web, tmp = mhw
    if ps is not None:
        (web / "ps").write_text(ps)
    if ss is not None:
        (web / "ss").write_text(ss)
    r = run(f'mhw_check "{tmp}/out"')
    assert r.returncode != 0 and why in r.stderr, r.stderr
    assert not (tmp / "out").exists()     # no GET after a failed process check


def test_service_order_was_approved_and_ran_once():
    section = TEXT[TEXT.index("### Dask and Zarr evidence"):
                   TEXT.index("### MHW post-start smoke")]
    flat = " ".join(section.split())
    assert "### Service handling: stop first (approved; ran once on 2026-11-03)" in section
    assert "That one run is all the production evidence there is." in flat
    assert "before 2026-11-03 it had never run in production" in flat
    assert "Decision: stop the Dask scheduler too." in flat
    assert "Stopping the APIs does not remove the import risk." in flat
    assert "It shows one moment, not what will arrive during a later window." in flat
    for heading in ("Tested:", "Derived from source, not run against the real services:",
                    "Unknown until the window:"):
        assert heading in flat, heading
    for overclaim in ("production-validated", "validated in production",
                      "(recommended)", "Recommendation:", "race is bounded",
                      "No running process imports Zarr", "identical 2.18.6 code",
                      "Zarr code", "pre_stop kills"):
        assert overclaim not in flat, overclaim
    sheet = " ".join(TEXT[TEXT.index("### Production run sheet"):
                          TEXT.index("## Operational Notes")].split())
    assert "Do not run `apply` while any item is open." in sheet
    for item in ("- [x] Owner: approve the stop-first order",
                 "- [x] MHW maintainer: agree to stopping and starting",
                 "- [x] Owner and MHW maintainer: the window",
                 "- [x] Owner: reachable during the whole window"):
        assert item in sheet, item
    assert "Services start only against a known package state" in sheet
    assert "With `STATE unknown`, nothing starts." in sheet


def test_no_runbook_text_claims_pm2_runs_pre_stop():
    flat = " ".join(TEXT.split())
    assert "pre_stop` kills every" not in flat
    assert "pre_stop of `tide` kills" not in flat
    assert "PM2 5.4.2 never runs" in flat


# --- Run sheet: preflight B ---------------------------------------------------

PREFLIGHT_B = _block_with("OK preflight B")


@pytest.fixture
def preflight_b(tmp_path):
    """Preflight B with the production paths moved into tmp_path and every
    external command replaced by a stub driven by files in tmp_path/w."""
    w = tmp_path / "w"
    w.mkdir()
    pm2h = tmp_path / "pm2home"
    pm2h.mkdir()
    (pm2h / "pm2.pid").write_text("3352\n")
    tls = tmp_path / "tls"
    for f in ("certs/ca.crt", "certs/mhw-client.crt", "private/mhw-client.key"):
        (tls / f).parent.mkdir(parents=True, exist_ok=True)
        (tls / f).write_text("")
    src = tmp_path / "src"
    (src / "conf").mkdir(parents=True)
    stubs = {
        "pm2_restart_check.sh": '#!/bin/bash\necho "daemon ok"\n',
        "pm2_app_lifecycle.sh": ('#!/bin/bash\nmode=$1; shift\n'
                                 'while [ $# -gt 0 ]; do case "$1" in --name) n=$2; shift 2 ;; *) shift ;; esac; done\n'
                                 'if [ "$mode" = pid ]; then echo 101867; exit 0; fi\n'
                                 'echo "$(cat "$W/status.$n" 2>/dev/null || echo online) 1 0"\n'),
        "dask_scheduler_check.sh": '#!/bin/bash\necho "$*" > "$W/dask.args"\n[ ! -e "$W/dask.fail" ]\n',
    }
    for name, body in stubs.items():
        (src / "conf" / name).write_text(body)
        (src / "conf" / name).chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "ps").write_text(
        '#!/bin/bash\nwhile [ $# -gt 0 ]; do case "$1" in -p) p=$2; shift 2 ;; *) shift ;; esac; done\n'
        'cat "$W/ps.$p"\n')
    (bindir / "pgrep").write_text('#!/bin/bash\n[ -e "$W/pgrep.hit" ]\n')
    for f in ("ps", "pgrep"):
        (bindir / f).chmod(0o755)
    (w / "ps.3352").write_text(f"PM2 v5.4.2: God Daemon ({pm2h})\n")
    (w / "ps.96946").write_text("bash /home/odbadmin/proj/marineheatwave/API/conf/start_app.sh\n")
    block = (PREFLIGHT_B.replace("/home/odbadmin/.pm2", str(pm2h))
             .replace("/home/odbadmin/.config/dask/tls", str(tls)))

    def run():
        env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path),
               "SRC": str(src), "W": str(w)}
        return subprocess.run(["bash", "-c", block], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=60)
    return run, w


def test_preflight_b_passes_and_asks_dask_for_the_nanny_and_clients(preflight_b):
    run, w = preflight_b
    r = run()
    assert r.returncode == 0, r.stderr
    assert "OK preflight B" in r.stdout
    assert (w / "dask.args").read_text().split() == [
        "ready", "--workers", "1", "--nanny-pid", "101867", "--clients", "4",
        "--timeout", "10"]


@pytest.mark.parametrize("change, why", [
    ("version", "check pre_stop support"),
    ("launcher", "no longer PID 96946"),
    ("update", "the MHW update is running"),
    ("stopped", "dask-worker is not online"),
    ("dask", "Dask is not one worker"),
])
def test_preflight_b_refuses(preflight_b, change, why):
    run, w = preflight_b
    if change == "version":
        (w / "ps.3352").write_text((w / "ps.3352").read_text().replace("5.4.2", "6.0.1"))
    elif change == "launcher":
        (w / "ps.96946").write_text("sleep 60\n")
    elif change == "update":
        (w / "pgrep.hit").write_text("")
    elif change == "stopped":
        (w / "status.dask-worker").write_text("stopped")
    else:
        (w / "dask.fail").write_text("")
    r = run()
    assert r.returncode != 0
    assert why in r.stderr and "do not apply" in r.stderr
    assert "OK preflight B" not in r.stdout


# --- Run sheet: maintenance helpers ------------------------------------------

HELPERS = _block_with("start_services() (")
QUIESCE_SCRIPT = DOC.parents[1] / "conf" / "py311_quiescent.sh"

# pm2_app_lifecycle.sh stand-in: one status file per app; stop and start flip
# it, FAIL_AT ("start tide", "stop dask-worker", ...) fails that one call.
FAKE_LIFE = r'''#!/bin/bash
mode=$1; shift
n=""; match=""; exe=""
while [ $# -gt 0 ]; do
  case "$1" in --name) n=$2; shift 2 ;; --match) match=$2; shift 2 ;;
    --expect-exec) exe=$2; shift 2 ;; *) shift ;; esac
done
f="$W/status.$n"
case "$mode" in
  status) echo "$(cat "$f") 1 0" ;;
  pid) echo 101867 ;;
  stop|start)
    echo "$mode $n match=$match exe=$exe" >> "$STEPS_LOG"
    [ "${FAIL_AT:-}" != "$mode $n" ] || exit 1
    if [ "$mode" = stop ]; then echo stopped > "$f"; else echo online > "$f"; fi ;;
esac
'''
FAKE_STEP = '#!/bin/bash\necho "$(basename "$0") $*" >> "$STEPS_LOG"\n[ "${FAIL_AT:-}" != "$(basename "$0") $1" ]\n'


@pytest.fixture
def helpers(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    src = tmp_path / "src"
    (src / "conf").mkdir(parents=True)
    for name, body in (("pm2_app_lifecycle.sh", FAKE_LIFE), ("https_smoke.sh", FAKE_STEP),
                       ("dask_scheduler_check.sh", FAKE_STEP)):
        (src / "conf" / name).write_text(body)
        (src / "conf" / name).chmod(0o755)
    proc = tmp_path / "proc"
    proc.mkdir()
    # The real quiescence script, reading a fake /proc; and, unless a test
    # passes the real one, a root_quiescent stand-in that records the call
    # and runs that script as is.
    quiesce = QUIESCE_SCRIPT.read_text().replace("PROC=/proc\n", f"PROC={proc}\n")
    assert quiesce != QUIESCE_SCRIPT.read_text()
    (src / "conf" / "py311_quiescent.sh").write_text(quiesce)
    (src / "conf" / "py311_quiescent.sh").chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "steps.log"
    (tmp_path / "d-mhw-before").mkdir()
    (tmp_path / "d-mhw-before" / "point.json").write_text("[]")
    block = HELPERS
    mhw_stub = 'mhw_check() { echo "mhw_check $*" >> "$STEPS_LOG"; [ "${FAIL_AT:-}" != mhw_check ]; }\n'

    root_stub = ('root_quiescent() { echo "root_quiescent $*" >> "$STEPS_LOG"; '
                 '"$SRC/conf/py311_quiescent.sh" "$@"; }\n')

    def run(cmd, status=None, fail="", root=None):
        for a in ("dask-scheduler", "dask-worker", "tide", "mhwapi"):
            (w / f"status.{a}").write_text((status or {}).get(a, "online"))
        log.unlink(missing_ok=True)
        env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path), "SRC": str(src),
               "DASKC": str(src / "conf" / "dask_scheduler_check.sh"),
               "D": str(tmp_path / "d"), "W": str(w), "STEPS_LOG": str(log),
               "FAIL_AT": fail}
        root_def = root_stub if root is None else root
        r = subprocess.run(["bash", "-c", mhw_stub + root_def + block + "\n" + cmd], env=env,
                           cwd=tmp_path, capture_output=True, text=True, timeout=60)
        return r, [" ".join(l.split()[:2]) if not l.startswith("dask_scheduler_check.sh")
                   else l for l in (log.read_text().splitlines() if log.exists() else [])]
    return run, proc


def test_app_passes_the_match_word_and_executable_per_app(helpers):
    run, _ = helpers
    r, _ = run("app stop mhwapi && app stop tide && app stop dask-worker && app stop dask-scheduler")
    assert r.returncode == 0, r.stderr
    log = (helpers[1].parent / "steps.log").read_text().splitlines()
    py = "/home/odbadmin/.pyenv/versions/py311/bin"
    assert log == [
        f"stop mhwapi match=mhw_app:app exe={MHW_LAUNCHER}",
        f"stop tide match=tide_app:app exe={py}/gunicorn",
        f"stop dask-worker match={py}/dask-worker exe={py}/dask-worker",
        f"stop dask-scheduler match={py}/dask-scheduler exe={py}/dask-scheduler",
    ]
    r, _ = run("app stop gateway")
    assert r.returncode != 0 and "unknown app" in r.stderr


def test_stop_services_order_and_quiescence(helpers):
    run, _ = helpers
    r, steps = run("stop_services")
    assert r.returncode == 0, r.stderr
    # The root quiescence check comes last, after every service stopped.
    assert steps == ["stop mhwapi", "stop tide", "dask_scheduler_check.sh drained",
                     "stop dask-worker", "stop dask-scheduler", "root_quiescent"]
    assert "OK quiescent" in r.stdout and "OK services stopped" in r.stdout


@pytest.mark.parametrize("fail, done", [
    ("stop tide", ["stop mhwapi", "stop tide"]),
    ("dask_scheduler_check.sh drained",
     ["stop mhwapi", "stop tide", "dask_scheduler_check.sh drained"]),
    ("stop dask-worker", ["stop mhwapi", "stop tide", "dask_scheduler_check.sh drained",
                          "stop dask-worker"]),
])
def test_stop_services_stops_at_the_first_failure(helpers, fail, done):
    run, _ = helpers
    r, steps = run("stop_services && echo APPLY_WOULD_RUN", fail=fail)
    assert r.returncode != 0
    assert steps == done
    assert "APPLY_WOULD_RUN" not in r.stdout


def test_stop_services_skips_stopped_apps_and_the_drain_without_a_scheduler(helpers):
    run, _ = helpers
    r, steps = run("stop_services", status={"mhwapi": "stopped", "dask-scheduler": "stopped"})
    assert r.returncode == 0, r.stderr
    assert steps == ["stop tide", "stop dask-worker", "root_quiescent"]
    assert "note: mhwapi already stopped" in r.stdout


@pytest.mark.parametrize("where", ["cmdline", "maps"])
def test_py311_quiescent_finds_a_process_using_py311(helpers, where):
    run, proc = helpers
    (proc / "4242").mkdir()
    py = "/home/odbadmin/.pyenv/versions/py311/"
    (proc / "4242" / "cmdline").write_bytes(
        (py + "bin/python3.11\0x.py\0").encode() if where == "cmdline" else b"python\0x.py\0")
    (proc / "4242" / "maps").write_text(
        f"7f00 r-xp 0 00:00 0 {py}lib/python3.11/site-packages/numpy/core/_m.so\n"
        if where == "maps" else "7f00 r-xp 0 00:00 0 /usr/lib/libc.so\n")
    r, steps = run("stop_services && echo APPLY_WOULD_RUN")
    assert r.returncode != 0
    assert "processes use py311" in r.stderr and "4242" in r.stderr
    assert "APPLY_WOULD_RUN" not in r.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_stop_services_fails_closed_on_a_process_it_cannot_inspect(helpers):
    # Regression (Codex review of PR #4): an unreadable /proc/<pid>/maps was
    # counted and the check passed. A live process that cannot be inspected
    # may use py311, so the stop must not reach apply.
    run, proc = helpers
    (proc / "77").mkdir()
    (proc / "77" / "cmdline").write_bytes(b"/usr/sbin/sshd\0")
    (proc / "77" / "status").write_text("Uid:\t0\t0\t0\t0\n")
    (proc / "77" / "maps").write_text("")
    (proc / "77" / "maps").chmod(0)
    try:
        r, steps = run("stop_services && echo APPLY_WOULD_RUN")
    finally:
        (proc / "77" / "maps").chmod(0o644)
    assert r.returncode != 0
    assert "could not be inspected" in r.stderr and "77 uid=0" in r.stderr
    assert "APPLY_WOULD_RUN" not in r.stdout and "OK quiescent" not in r.stdout


def test_quiescence_runs_as_root_in_the_run_sheet(helpers):
    run, _ = helpers
    r, _ = run("py311_quiescent")
    assert r.returncode == 0, r.stderr
    log = (helpers[1].parent / "steps.log").read_text()
    assert "root_quiescent" in log
    # Preflight D runs a root-owned, hash-checked copy, not the checkout file
    # (see the preflight D tests below).
    preflight = [b for b in BLOCKS if "--inspectable-only" in b]
    assert preflight == [ROOT_D]
    assert ROOT_D.endswith("}\n" + ROOT_D_CALL)


def test_start_services_order(helpers):
    run, _ = helpers
    stopped = {a: "stopped" for a in ("dask-scheduler", "dask-worker", "tide", "mhwapi")}
    r, steps = run('start_services "$D-smoke" "$D-mhw-after"', status=stopped)
    assert r.returncode == 0, r.stderr
    d = str(helpers[1].parent / "d")
    assert steps == [
        "start dask-scheduler", "dask_scheduler_check.sh ready --workers 0",
        "start dask-worker", "dask_scheduler_check.sh ready --workers 1 --nanny-pid 101867",
        "start tide", "https_smoke.sh --host",
        "start mhwapi", f"mhw_check {d}-mhw-after",
        "dask_scheduler_check.sh ready --workers 1 --nanny-pid 101867 --clients 4"]
    assert "OK services started" in r.stdout


@pytest.mark.parametrize("fail, last", [
    ("start dask-scheduler", "start dask-scheduler"),
    ("start dask-worker", "start dask-worker"),
    ("dask_scheduler_check.sh ready", "dask_scheduler_check.sh ready --workers 0"),
    ("https_smoke.sh --host", "https_smoke.sh --host"),
    ("mhw_check", None),
])
def test_start_services_stops_at_the_first_failure(helpers, fail, last):
    run, _ = helpers
    stopped = {a: "stopped" for a in ("dask-scheduler", "dask-worker", "tide", "mhwapi")}
    # As in the run sheet's recovery chains: inside an && list.
    r, steps = run('true && start_services "$D-smoke" "$D-mhw-after" && echo NEXT',
                   status=stopped, fail=fail)
    assert r.returncode != 0
    assert "OK services started" not in r.stdout and "NEXT" not in r.stdout
    if last:
        assert steps[-1] == last
    else:
        assert steps[-1].startswith("mhw_check")
    if fail in ("start dask-scheduler", "start dask-worker", "dask_scheduler_check.sh ready"):
        assert "start tide" not in steps and "start mhwapi" not in steps


def test_start_services_starts_only_what_is_down(helpers):
    run, _ = helpers
    r, steps = run('start_services "$D-s" "$D-m"', status={"tide": "errored", "mhwapi": "stopped"})
    assert r.returncode == 0, r.stderr
    assert [s for s in steps if s.startswith("start")] == ["start tide", "start mhwapi"]
    assert steps[0] == "dask_scheduler_check.sh ready --workers 1"
    assert "note: dask-scheduler already online" in r.stdout


def test_start_services_refuses_an_app_in_an_unexpected_state(helpers):
    run, _ = helpers
    r, steps = run('start_services "$D-s" "$D-m"', status={"dask-scheduler": "launching"})
    assert r.returncode != 0 and "unexpected state" in r.stderr
    assert steps == []


def test_recovery_blocks_gate_starts_on_a_known_state():
    r0 = [b for b in BLOCKS if 'start_services "$D-r0-smoke"' in b]
    assert len(r0) == 1
    assert _chain(r0[0]) == ['"$ZSTATE" --dir "$D" --expect before',
                             'start_services "$D-r0-smoke" "$D-mhw-r0"']
    r2 = " ".join(TEXT.split())
    assert '`"$ZSTATE" --dir "$D" --expect after && start_services "$D-r2-smoke" "$D-mhw-r2"`' in r2


# --- Run sheet: preflight D, the owner's read-only root check -----------------

ROOT_D = _block_with("py311_quiescent.sh\" \"$@\" <<'EOF'")
ROOT_D_CALL = "root_quiescent --inspectable-only\n"
ROOT_D_LAUNCHER, _, _rest = ROOT_D.partition("<<'EOF'\n")
ROOT_D_BODY = _rest.split("\nEOF\n")[0] + "\n"
ROOT_SYS_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
ROOT_TOOLS = {"id": 1, "stat": 2, "mktemp": 1, "install": 1, "sha256sum": 1}

# Stand-ins for the root block's absolute-path tools, so it runs without root
# on macOS (BSD tools) and Linux alike. They log to calls.log next to them and
# read their controls from files there, since the block runs under env -i.
STUB_HEAD = '''#!/usr/bin/python3 -I
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
def log(*a):
    with open(os.path.join(here, "calls.log"), "a") as f:
        f.write(" ".join(a) + "\\n")
def control(name):
    p = os.path.join(here, name)
    return open(p).read() if os.path.exists(p) else None
'''
ROOT_STUBS = {
    "id": '''log("id", *sys.argv[1:])
print((control("uid") or "0").strip())
''',
    "stat": '''import grp, pwd
log("stat", *sys.argv[1:])
args, fmt, files = sys.argv[1:], None, []
while args:
    a = args.pop(0)
    if a == "-c":
        fmt = args.pop(0)
    elif a != "-L":
        files.append(a)
for f in files:
    if f == "/usr/bin/python3" and control("python_stat") is not None:
        out = control("python_stat").strip()
        if not out:
            sys.exit(1)
        print(out)
        continue
    st = os.stat(f)
    print(fmt.replace("%U", pwd.getpwuid(st.st_uid).pw_name)
             .replace("%G", grp.getgrgid(st.st_gid).gr_name)
             .replace("%a", "%o" % (st.st_mode & 0o7777)).replace("%n", f))
''',
    "mktemp": '''import random, string
log("mktemp", *sys.argv[1:])
assert sys.argv[1] == "-d" and sys.argv[2].endswith("XXXXXX")
d = sys.argv[2][:-6] + "".join(random.choice(string.ascii_letters) for _ in range(6))
os.mkdir(d, 0o700)
print(d)
''',
    "install": '''import shutil
log("install", *sys.argv[1:])
args = sys.argv[1:]
mode = int(args[args.index("-m") + 1], 8)
src, dst = args[args.index("--") + 1:]
shutil.copyfile(src, dst)
os.chmod(dst, mode)
''',
    "sha256sum": '''import hashlib
log("sha256sum", *sys.argv[1:])
assert sys.argv[1:] == ["-c", "-"]
bad = 0
for line in sys.stdin:
    want, path = line.rstrip("\\n").split("  ", 1)
    ok = hashlib.sha256(open(path, "rb").read()).hexdigest() == want
    print("%s: %s" % (path, "OK" if ok else "FAILED"))
    bad += not ok
if bad:
    print("sha256sum: WARNING: %d computed checksum did NOT match" % bad, file=sys.stderr)
    sys.exit(1)
''',
}
# The checker stand-in: logs its arguments, may leave a file beside itself so
# that os.rmdir fails, and exits with the given status.
FAKE_CHECKER = '''#!/bin/bash
echo "q.sh $*" >> "{log}"
[ -z "{extra}" ] || : > "$(dirname "$0")/extra"
echo "checker ran"
exit {code}
'''



def test_preflight_c_is_only_the_state_check():
    assert BLOCKS.count('"$ZSTATE" --dir "$D" --expect before\n') == 1
    assert not [b for b in BLOCKS if "--inspectable-only" in b and b is not ROOT_D]


def test_root_quiescent_runs_a_hash_checked_root_copy_from_an_empty_environment():
    assert ROOT_D.endswith("}\n" + ROOT_D_CALL)
    assert " ".join(ROOT_D_LAUNCHER.replace("\\\n", " ").split()).endswith(
        f"root_quiescent() {{ /usr/bin/sudo /usr/bin/env -i PATH={ROOT_SYS_PATH} /bin/bash "
        '--noprofile --norc -s -- "$SRC/conf/py311_quiescent.sh" "$@"')
    import hashlib
    pinned = re.findall(r"^H=([0-9a-f]{64})$", ROOT_D_BODY, re.M)
    assert pinned == [hashlib.sha256(QUIESCE_SCRIPT.read_bytes()).hexdigest()]
    lines = _commands(ROOT_D_BODY)
    assert lines[:3] == ["set -euo pipefail", "umask 077", f"export PATH={ROOT_SYS_PATH}"]
    pos = {k: next(i for i, l in enumerate(lines) if k in l) for k in (
        '[ "$#" = 1 ]', "/usr/bin/id -u", "command -v python3", "/usr/bin/stat -L",
        "/usr/bin/mktemp", "trap ", "/usr/bin/install", "/usr/bin/sha256sum",
        '"$T/q.sh" ${M:+"$M"}')}
    assert list(pos.values()) == sorted(pos.values())   # checks before the copy, trap right after mktemp
    assert "/usr/bin/mktemp -d /root/odbz-quiescent.XXXXXX" in ROOT_D_BODY
    assert "/usr/bin/install -m 0500 -o root -g root" in ROOT_D_BODY
    assert "/tmp" not in ROOT_D_BODY
    # Nothing outside the checked set runs: no rm or rmdir, every tool by path.
    for line in lines:
        assert not re.search(r"(^|[\s;&|(])(/usr)?(/bin/)?rm(dir)?\s", line), line
    for tool in ROOT_TOOLS:
        assert not re.search(rf"(^|[\s;&|(]){tool}\s", ROOT_D_BODY.replace(f"/usr/bin/{tool}", "")), tool
    assert "os.unlink(f)" in ROOT_D_BODY and "os.rmdir(d)" in ROOT_D_BODY


def test_step_6_quiescence_goes_through_root_quiescent():
    assert "py311_quiescent() { root_quiescent; }" in HELPERS
    assert "py311_quiescent.sh" not in HELPERS.replace("root_quiescent", "")
    assert not re.search(r"(^|[\s;&|(])s[u]do\s", HELPERS)
    assert re.search(r"stop_services\(\) \(\n(  #.*\n)*  declare -F root_quiescent ", HELPERS)


def _root_sandbox(tmp_path):
    """Stubs for the root block's tools, a stand-in for /root, a checker log."""
    if not Path("/usr/bin/python3").exists():
        pytest.skip("needs /usr/bin/python3, as on VM24")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in ROOT_STUBS.items():
        (stubs / name).write_text(STUB_HEAD + body)
        (stubs / name).chmod(0o755)
    base = tmp_path / "rootdir"
    base.mkdir(mode=0o700)
    return stubs, base, tmp_path / "checker.log"


def _root_function(stubs, base, checker):
    """root_quiescent as defined in step 4, runnable without root: sudo is
    dropped (env -i and everything after it stay), the tools are the stubs,
    /root is BASE, and H pins CHECKER."""
    import hashlib
    text = ROOT_D[:-len(ROOT_D_CALL)]
    assert text.count("/usr/bin/sudo /usr/bin/env -i ") == 1
    text = text.replace("/usr/bin/sudo /usr/bin/env -i ", "/usr/bin/env -i ")
    for tool, n in ROOT_TOOLS.items():
        assert text.count(f"/usr/bin/{tool} ") == n, tool
        text = text.replace(f"/usr/bin/{tool} ", f"{stubs}/{tool} ")
    assert text.count("/root/odbz-quiescent.") == 1
    text = text.replace("/root/odbz-quiescent.", f"{base}/odbz-quiescent.")
    text, n = re.subn(r"^H=[0-9a-f]{64}$", "H=" + hashlib.sha256(checker.encode()).hexdigest(),
                      text, flags=re.M)
    assert n == 1
    return text


def _root_controls(stubs, uid="0", python_stat=None):
    (stubs / "uid").write_text(uid)
    (stubs / "python_stat").unlink(missing_ok=True)
    if python_stat is not None:
        (stubs / "python_stat").write_text(python_stat)
    (stubs / "calls.log").unlink(missing_ok=True)


def _lines(p):
    return [l.rstrip() for l in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def root_d(tmp_path):
    stubs, base, log = _root_sandbox(tmp_path)
    src = tmp_path / "src"
    (src / "conf").mkdir(parents=True)

    def run(code=0, extra="", uid="0", python_stat=None, tamper=False, call=ROOT_D_CALL):
        checker = FAKE_CHECKER.format(log=log, extra=extra, code=code)
        (src / "conf" / "py311_quiescent.sh").write_text(
            checker + ("# swapped after the hash was taken\n" if tamper else ""))
        _root_controls(stubs, uid, python_stat)
        log.unlink(missing_ok=True)
        r = subprocess.run(["bash", "-c", _root_function(stubs, base, checker) + call],
                           env={"PATH": "/usr/bin:/bin", "SRC": str(src)},
                           capture_output=True, text=True, timeout=60)
        return r, _lines(stubs / "calls.log"), _lines(log), sorted(p.name for p in base.iterdir())
    return run


@pytest.mark.parametrize("code", [0, 1, 3])
def test_root_preflight_keeps_the_check_status_and_removes_its_copy(root_d, code):
    r, calls, ran, left = root_d(code=code)
    assert r.returncode == code, r.stderr
    assert ran == ["q.sh --inspectable-only"]
    assert f"exit {code}" in r.stdout and "q.sh: OK" in r.stdout
    assert any(c.startswith("install -m 0500 -o root -g root -- ") for c in calls)
    assert left == [] and "WARN: could not remove" not in r.stderr


def test_root_quiescent_without_the_flag_runs_the_full_check(root_d):
    r, _, ran, left = root_d(call="root_quiescent\n")
    assert r.returncode == 0, r.stderr
    assert ran == ["q.sh"] and left == []


@pytest.mark.parametrize("call", ["root_quiescent --all\n",
                                  "root_quiescent --inspectable-only --proc /x\n",
                                  "root_quiescent ''\n"])
def test_root_quiescent_refuses_other_arguments_before_copying(root_d, call):
    r, calls, ran, left = root_d(call=call)
    assert r.returncode == 2 and "FAIL: arguments must be" in r.stderr
    assert not [c for c in calls if c.split()[0] in ("id", "mktemp", "install")]
    assert ran == [] and left == []


def test_root_preflight_never_runs_a_copy_whose_hash_differs(root_d):
    r, calls, ran, left = root_d(tamper=True)
    assert r.returncode == 1
    assert "q.sh: FAILED" in r.stdout and ran == []
    assert left == [] and "WARN: could not remove" not in r.stderr


@pytest.mark.parametrize("code", [0, 1])
def test_root_preflight_cleanup_failure_warns_and_keeps_the_status(root_d, code):
    r, _, ran, left = root_d(code=code, extra="1")
    assert r.returncode == code
    assert ran == ["q.sh --inspectable-only"]
    assert "WARN: could not remove" in r.stderr
    assert len(left) == 1 and left[0].startswith("odbz-quiescent.")


@pytest.mark.parametrize("uid, python_stat, why", [
    ("1000", None, "FAIL: not uid 0"),
    ("0", "odbadmin 755", "FAIL: /usr/bin/python3 is 'odbadmin' mode '755'"),
    ("0", "root 775", "FAIL: /usr/bin/python3 is 'root' mode '775'"),
    ("0", "root 757", "FAIL: /usr/bin/python3 is 'root' mode '757'"),
    ("0", "root rwx", "FAIL: /usr/bin/python3 is 'root' mode 'rwx'"),
    ("0", "", "FAIL: /usr/bin/python3 is '?' mode '?'"),
])
def test_root_preflight_stops_before_copying_anything(root_d, uid, python_stat, why):
    r, calls, ran, left = root_d(uid=uid, python_stat=python_stat)
    assert r.returncode == 1 and why in r.stderr
    assert not [c for c in calls if c.split()[0] in ("mktemp", "install", "sha256sum")]
    assert ran == [] and left == []


# --- Step 6: stop_services with the real root_quiescent ------------------------

@pytest.fixture
def stop_with_root(helpers, tmp_path):
    run, _ = helpers
    stubs, base, log = _root_sandbox(tmp_path)
    checker_path = tmp_path / "src" / "conf" / "py311_quiescent.sh"

    def go(code=0, tamper=False, uid="0"):
        checker = FAKE_CHECKER.format(log=log, extra="", code=code)
        checker_path.write_text(checker + ("# swapped after the hash was taken\n" if tamper else ""))
        _root_controls(stubs, uid)
        log.unlink(missing_ok=True)
        r, steps = run("stop_services && echo APPLY_WOULD_RUN",
                       root=_root_function(stubs, base, checker))
        return r, steps, _lines(log), sorted(p.name for p in base.iterdir())
    return go


STOPS = ["stop mhwapi", "stop tide", "dask_scheduler_check.sh drained",
         "stop dask-worker", "stop dask-scheduler"]


def test_stop_services_passes_through_the_full_root_check(stop_with_root):
    r, steps, ran, left = stop_with_root()
    assert r.returncode == 0, r.stderr
    assert steps == STOPS and ran == ["q.sh"]           # full check, no flag
    assert "q.sh: OK" in r.stdout and "OK services stopped" in r.stdout
    assert "APPLY_WOULD_RUN" in r.stdout and left == []


@pytest.mark.parametrize("change, why", [
    ({"tamper": True}, "q.sh: FAILED"),
    ({"code": 1}, "exit 1"),
    ({"uid": "1000"}, "FAIL: not uid 0"),
])
def test_stop_services_halts_when_the_root_check_does_not_pass(stop_with_root, change, why):
    r, steps, ran, left = stop_with_root(**change)
    assert r.returncode != 0
    assert why in r.stdout + r.stderr
    assert steps == STOPS                       # stopped, then the check failed: R0
    assert ran == ([] if "code" not in change else ["q.sh"])   # a swapped file never runs
    assert "OK services stopped" not in r.stdout and "APPLY_WOULD_RUN" not in r.stdout
    assert left == []


def test_stop_services_refuses_to_stop_anything_without_root_quiescent(helpers):
    run, _ = helpers
    r, steps = run("stop_services && echo APPLY_WOULD_RUN", root="")
    assert r.returncode != 0 and "root_quiescent is not defined" in r.stderr
    assert steps == [] and "APPLY_WOULD_RUN" not in r.stdout


# --- Records: the owner's preflight D on VM24 ----------------------------------

PREFLIGHT_D_OUTPUT = """\
root:root 700 /root/odbz-quiescent.E2c1M5
root:root 500 /root/odbz-quiescent.E2c1M5/q.sh
/root/odbz-quiescent.E2c1M5/q.sh: OK
OK inspectable: all 491 live processes could be read
exit 0
"""


def _section(title):
    start = TEXT.index(title)
    end = TEXT.find("\n### ", start + len(title))
    return TEXT[start:end]


def _checklist():
    sheet = TEXT[TEXT.index("### Production run sheet"):TEXT.index("Only Zarr may change.")]
    return [" ".join(i.split()) for i in re.findall(r"^- \[[ x]\] .*?(?=^- \[|\Z)", sheet,
                                                    flags=re.S | re.M)]


def test_preflight_d_record_keeps_the_owner_output_verbatim():
    record = _section("### VM24 preflight D record (read-only, 2026-10-30)")
    outputs = re.findall(r"^ *```text\n(.*?)^ *```", record, flags=re.S | re.M)
    assert [textwrap.dedent(o) for o in outputs] == [PREFLIGHT_D_OUTPUT]
    flat = " ".join(record.split())
    assert "2026-10-30 15:17:38 CST (VM24 local time, Asia/Taipei): PASS, exit 0" in flat
    assert "No `WARN` was printed, so the trap removed the copy and its directory." in flat
    # The checker the copy matched is the one in this commit.
    import hashlib
    assert hashlib.sha256(QUIESCE_SCRIPT.read_bytes()).hexdigest() in flat
    assert "`/home/odbadmin/tmp/tide-zarr-ea22a03`" in flat


def test_preflight_d_is_recorded_as_access_only_not_as_apply_readiness():
    flat = " ".join(_section("### VM24 preflight D record (read-only, 2026-10-30)").split())
    assert "What it does not show: that no process used py311." in flat
    assert "must still pass in the window after every service has stopped" in flat
    assert "This does not make `apply` runnable and is not a deployment." in flat
    # The Zarr maintenance part only: the runtime deployment notes above it
    # define when that other deployment "is complete".
    zarr = " ".join(TEXT[TEXT.index("### Dask and Zarr evidence"):
                         TEXT.index("## Operational Notes")].split()).lower()
    for overclaim in ("apply is ready", "ready to apply", "apply can now run",
                      "deployment complete", "deployment is complete", "deployed to production",
                      "py311 is quiescent", "showed that no process used py311",
                      "confirmed that no process uses py311", "quiescence passed"):
        assert overclaim not in zarr, overclaim
    items = _checklist()
    done = [i for i in items if i.startswith("- [x] Owner, before the window: preflight D")]
    assert len(done) == 1
    assert "does not show that no process used py311" in done[0]
    assert "does not make `apply` runnable" in done[0]
    # The in-window checks were ticked only with their own 2026-11-03 results;
    # the earlier access-only record above never stood in for them.
    full = [i for i in items if i.startswith(
        "- [x] Owner: root in the window for the full quiescence check of step 6")]
    assert len(full) == 1
    assert "PASS on 2026-11-03 at 08:03:43: `OK quiescent: none of 482 live processes" in full[0]
    pre = [i for i in items if i.startswith(
        "- [x] In the window: preflights A to D pass immediately before the stop.")]
    assert len(pre) == 1
    for result in ("PASS on 2026-11-03", "A at 08:00:28", "B at 08:00:38",
                   "C (`STATE before`) at 08:00:43", "D at 08:01:16"):
        assert result in pre[0], result


def test_window_is_recorded_and_no_cron_follow_up_is_listed():
    items = _checklist()
    window = [i for i in items if "the window, with its date and time" in i]
    assert len(window) == 1 and window[0].startswith("- [x] Owner and MHW maintainer")
    assert "Answer: 2026-11-03 08:00–09:00 (Asia/Taipei), set by the owner." in window[0]
    assert "The owner is also the MHW maintainer" in window[0]
    assert "no window is set yet" not in window[0]
    for item in items:
        if item.startswith("- [ ]"):
            low = item.lower()
            assert not ("cron" in low and re.search(r"pause|investigate|confirm", low)), item


def test_checklist_records_an_answer_for_every_gate():
    items = _checklist()
    gates = items[items.index(next(i for i in items if i.startswith(
        "- [x] Owner and MHW maintainer: the window"))):]
    assert len(gates) == 11
    for gate in gates:
        assert gate.startswith("- [x] "), gate
        assert "Answer:" in gate or "PASS on 2026-11-03" in gate, gate
    assert "Do not run `apply` while any item is open." in " ".join(TEXT.split())
    assert ("The sign-off answers below were given on 2026-11-03 before 08:00, when the "
            "window started.") in " ".join(TEXT.split())


# --- Final readiness: the run sheet as one sequence ----------------------------

SHEET = TEXT[TEXT.index("### Production run sheet"):TEXT.index("## Operational Notes")]
ZARR_PART = TEXT[TEXT.index("## Py311 Zarr alignment"):TEXT.index("## Operational Notes")]
SHEET_BLOCKS = [textwrap.dedent(b) for _, b in
                re.findall(r"^( *)```bash\n(.*?)^\1```", SHEET, flags=re.S | re.M)]
STEP_1_CHECK = _block_with("OK checkout:")
RUN_SHEET_SCRIPTS = {"py311_zarr_align.sh", "py311_zarr_state.sh", "py311_quiescent.sh",
                     "pm2_app_lifecycle.sh", "dask_scheduler_check.sh", "https_smoke.sh",
                     "pm2_restart_check.sh"}


def _flat(text):
    return " ".join(text.split())


def test_every_shell_fence_in_the_runbook_is_extracted():
    # test_shell_blocks_parse runs bash -n on BLOCKS, so none may be missed.
    assert len(BLOCKS) == len(re.findall(r"^ *```bash$", TEXT, flags=re.M))


def test_steps_run_in_order_from_checkout_to_the_final_checks():
    markers = ['"OK checkout: ', "OK preflight A", "OK preflight B",
               '"$ZSTATE" --dir "$D" --expect before\n   ```',
               "root_quiescent --inspectable-only\n   ```",
               "mhw_check() {", "stop_services() (",
               '&& mhw_log_id=$(stat',
               "   stop_services\n",
               'root_quiescent && "$ALIGN" apply --dir "$D"',
               'start_services "$D-smoke" "$D-mhw-after"',
               "OK no Dask fallback in the active err.log"]
    pos = [SHEET.index(m) for m in markers]
    assert pos == sorted(pos), markers
    numbered = re.findall(r"^(\d)\. ", SHEET[:SHEET.index("What to record here:")], flags=re.M)
    assert numbered == [str(n) for n in range(1, 10)]
    assert "one step at a time" in _flat(SHEET)
    assert "never paste several steps together" in _flat(SHEET)


def test_run_sheet_runs_only_reviewed_scripts_pinned_at_their_current_hash():
    import hashlib
    code = "\n".join(SHEET_BLOCKS)
    used = set(re.findall(r"conf/([\w.-]+\.sh)", code)) - {"start_app.sh"}  # MHW's launcher
    assert used == RUN_SHEET_SCRIPTS
    pinned = dict((name, h) for h, name in
                  re.findall(r"^([0-9a-f]{64})  conf/([\w.-]+\.sh)$", STEP_1_CHECK, flags=re.M))
    assert set(pinned) == RUN_SHEET_SCRIPTS
    for name, h in pinned.items():
        assert hashlib.sha256((DOC.parents[1] / "conf" / name).read_bytes()).hexdigest() == h, name
        assert (DOC.parents[1] / "conf" / name).exists()
    assert re.findall(r"^H=([0-9a-f]{64})$", ROOT_D_BODY, flags=re.M) == [pinned["py311_quiescent.sh"]]


def test_root_runs_only_the_checked_copy():
    # One root entry point, and it receives the checkout path only as the
    # source to copy.
    code = "\n".join(l for b in SHEET_BLOCKS for l in b.splitlines() if not l.startswith("#"))
    assert len(re.findall(r"\bsudo\b", code)) == 1
    assert "/usr/bin/sudo /usr/bin/env -i " in code
    assert not re.search(r"\bdoas\b|\bsu -", code)
    assert 'bash --noprofile --norc "$T/q.sh"' in ROOT_D_BODY
    assert '"$S"' in ROOT_D_BODY and ROOT_D_BODY.count('"$S"') == 1     # only install reads it
    assert '-- "$S" "$T/q.sh"' in ROOT_D_BODY
    assert '"$SRC/conf/py311_quiescent.sh"' not in HELPERS


def test_preflight_d_is_not_the_full_quiescence_check():
    assert "--inspectable-only" not in HELPERS
    assert "py311_quiescent() { root_quiescent; }" in HELPERS
    flat = _flat(SHEET)
    assert "Its `OK inspectable` is not `OK quiescent`: it says nothing about py311 use " \
           "and never replaces step 6." in flat
    assert "This must end with `OK quiescent` from the full root check" in flat
    assert "Only this check looks for py311 use, and it must print `OK quiescent`." in flat


def test_apply_runs_only_behind_the_full_root_check():
    applies = [c for c in ALL_COMMANDS if '"$ALIGN" apply' in c]
    assert applies == ['root_quiescent && "$ALIGN" apply --dir "$D" && "$ZSTATE" --dir "$D" --expect after']
    flat = _flat(SHEET)
    assert "Do not run `apply` while any item is open." in flat
    assert "Run this only after every checklist item is checked and step 6 printed " \
           "`OK services stopped`." in flat
    assert "Run this only after step 7 printed `OK apply` and `STATE after`." in flat


def test_apply_does_not_start_when_the_root_check_fails(align_chain, tmp_path):
    run, log, state = align_chain
    r = run(_align_block("apply"), root_fail="1")
    assert r.returncode != 0
    assert not (tmp_path / "zarr-align-x" / "applied").exists()
    assert (state / "zarr").read_text().strip() == "2.18.6"
    assert _steps(log) == []


def test_stop_services_refuses_to_stop_anything_without_a_baseline(helpers, tmp_path):
    run, _ = helpers
    (tmp_path / "d-mhw-before" / "point.json").unlink()
    r, steps = run("stop_services && echo APPLY_WOULD_RUN")
    assert r.returncode != 0 and "no MHW baseline" in r.stderr
    assert steps == [] and "APPLY_WOULD_RUN" not in r.stdout


def test_every_failure_has_a_stop_point_and_a_next_action():
    flat = _flat(SHEET)
    assert "**R0. Step 1, 2, 3, 4, 5, or 6 fails (nothing installed).**" in flat
    assert "**R1. Step 7 fails.**" in flat
    assert "**R2. Step 8 fails.**" in flat
    assert "**R3. Rollback is selected.**" in flat
    assert "**R4. Step 9 finds a problem.**" in flat
    table = re.findall(r"^\| (\d[^|]*?) \| [^|]+ \| [^|]+ \| (R\d[^|]*?) \|$", SHEET, flags=re.M)
    assert [(s.split(",")[0], n[:2]) for s, n in table] == [
        ("1 to 5", "R0"), ("6", "R0"), ("7", "R1"), ("8", "R2"), ("9", "R4")]
    assert "If this fails, follow R1." in flat and "follow R2." in flat and "follow R4." in flat
    assert "If it fails, nothing was installed: follow R0." in flat
    assert "restart nothing and do not roll back" in flat
    # A failed copy hash: nothing more runs from a checkout that may be altered.
    assert "run nothing more from `$SRC`, including the block above, and report." in flat
    assert "If it, `rollback`, or the state check fails, stop and report; nothing starts." in flat
    assert "If the shell is lost, its variables and functions are gone." in flat
    assert "Do not repeat steps 2, 3, or 6 to find out where things stand." in flat
    assert "accepts no second `apply`" in flat


def test_done_is_defined_and_needs_every_gate():
    flat = _flat(SHEET)
    assert "The maintenance is done only when all of these hold" in flat
    for must in ("step 7 printed `OK apply` and `STATE after`",
                 "step 8 printed `OK services started`",
                 "step 9 printed `OK no Dask fallback in the active err.log`"):
        assert must in flat, must
    assert "it does not deploy the v0.3.2 runtime files" in flat


def test_recovery_is_not_described_as_validated():
    recovery = _flat(TEXT[TEXT.index("### Recovery"):TEXT.index("## Operational Notes")])
    assert recovery.startswith("### Recovery Status: none of these branches has run on VM24, "
                               "and none is validated there.")
    assert "The PM2 rehearsal ran neither `apply` nor `rollback`." in recovery
    low = _flat(ZARR_PART).lower()
    for overclaim in ("rollback is validated", "rollback was validated", "rollback validated",
                      "recovery is validated", "recovery was validated", "rollback drill",
                      "rollback tested on vm24", "rollback verified on vm24",
                      "rollback ran on vm24", "recovery ran on vm24"):
        assert overclaim not in low, overclaim


def test_sign_offs_are_ticked_with_their_actual_source():
    items = _checklist()
    for gate in ("Owner and MHW maintainer: the window",
                 "Owner: approve the stop-first order",
                 "MHW maintainer: agree to stopping and starting",
                 "Owner or the maintainer of the host Dask runbook: confirm",
                 "Owner: accept the risk that the real `dask-scheduler`",
                 "Owner: reachable during the whole window",
                 "Owner: name who runs the run sheet",
                 "Reviewer: approve this run sheet",
                 "Operator: a checkout `SRC` of the approved commit",
                 "In the window: preflights A to D",
                 "Owner: root in the window for the full quiescence check"):
        assert [i for i in items if i.startswith("- [x] " + gate)], gate
        assert not [i for i in items if i.startswith("- [ ] " + gate)], gate
    # Each sign-off names where it came from: the owner is the MHW maintainer,
    # and Codex's review is a conclusion in conversation, not a GitHub review.
    mhw = next(i for i in items if i.startswith("- [x] MHW maintainer: agree to stopping"))
    assert "the MHW maintainer is the owner" in mhw
    assert "the owner's own confirmation before the window" in mhw
    reviewer = next(i for i in items if i.startswith("- [x] Reviewer: approve this run sheet"))
    for must in ("Codex reviewed PR #7", "found no blocking issue and recommended the merge",
                 "it is not a formal GitHub review, and PR #7 has no review on GitHub"):
        assert must in reviewer, must
    for item in (mhw, reviewer):
        assert "reported by the owner" not in item
    assert "GitHub formal approval" not in TEXT and "approved on GitHub" not in TEXT
    flat = _flat(ZARR_PART)
    assert "That was the owner's stated intent. It was not yet the approval of this exact " \
           "order" in flat
    assert "it was not the MHW maintainer's agreement or a confirmation from other Dask " \
           "users" in flat
    # Dates in this historical Zarr section must describe events already
    # recorded there; later deployment records are outside its scope.
    after = _flat(ZARR_PART)
    dates = set(re.findall(r"2026-1[12]-\d\d|2027-\d\d-\d\d", after)) - {"2027-11-25"}
    assert dates <= {"2026-11-02", "2026-11-03"}, dates
    assert "the next `update_mhw.sh` run on the 18th" in flat


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                   check=True, capture_output=True, text=True)


@pytest.fixture
def step_1(tmp_path):
    import shutil
    src = tmp_path / "src"
    (src / "conf").mkdir(parents=True)
    for name in RUN_SHEET_SCRIPTS:
        shutil.copy(DOC.parents[1] / "conf" / name, src / "conf" / name)
    _git(src, "init", "-q")
    _git(src, "add", ".")
    _git(src, "commit", "-q", "-m", "x")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, check=True,
                          capture_output=True, text=True).stdout.strip()
    sha = Path(shutil.which("sha256sum")).parent   # /sbin on macOS

    def run(sha_value):
        env = {"PATH": f"/usr/bin:/bin:{sha}", "HOME": str(tmp_path), "SRC": str(src)}
        if sha_value is not None:
            env["SHA"] = sha_value
        return subprocess.run(["bash", "-c", STEP_1_CHECK], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=60)
    return run, src, head


def test_step_1_passes_on_the_approved_clean_checkout(step_1):
    run, _, head = step_1
    r = run(head[:7])
    assert r.returncode == 0, r.stderr
    assert "seven scripts match" in r.stdout


@pytest.mark.parametrize("sha_value, why", [(None, "set SHA"), ("", "set SHA"), ("abc", "set SHA"),
                                            ("0000000", "is not at")])
def test_step_1_refuses_a_missing_or_wrong_commit(step_1, sha_value, why):
    run, _, _ = step_1
    r = run(sha_value)
    assert r.returncode != 0 and why in r.stderr and "OK checkout" not in r.stdout


def test_step_1_refuses_a_dirty_checkout(step_1):
    run, src, head = step_1
    (src / "conf" / "py311_quiescent.sh").write_text("#!/bin/bash\n")
    r = run(head[:7])
    assert r.returncode != 0 and "local changes" in r.stderr


def test_step_1_refuses_a_committed_script_that_differs_from_its_reviewed_hash(step_1):
    run, src, _ = step_1
    p = src / "conf" / "pm2_restart_check.sh"
    p.write_text(p.read_text() + "# changed\n")
    _git(src, "add", ".")
    _git(src, "commit", "-q", "-m", "y")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, check=True,
                          capture_output=True, text=True).stdout.strip()
    r = run(head)
    assert r.returncode != 0 and "does not match its reviewed hash" in r.stderr


# --- Step 9: the err.log check fails closed, whatever the log does -------------

STEP_5_MARK = _block_with("mhw_log_id=$(stat")
STEP_9_LOG = _block_with("OK no Dask fallback in the active err.log")
FALLBACK = "Dask scheduler unavailable; falling back to local execution."
MHW_LOG_PATH = "/home/odbadmin/proj/marineheatwave/API/tmp/err.log"
# GNU `stat -c`, which macOS lacks; a container run covers the real one.
FAKE_STAT = """#!/usr/bin/env python3
import os, sys
assert sys.argv[1] == "-c" and sys.argv[2] in ("%d:%i", "%d:%i %s %y")
try:
    st = os.stat(sys.argv[3])
except OSError as e:
    sys.exit("stat: %s" % e)
out = "%d:%d" % (st.st_dev, st.st_ino)
if sys.argv[2] != "%d:%i":
    out += " %d %d" % (st.st_size, st.st_mtime_ns)
print(out)
"""
NOTE = "NOTE err.log was rotated, replaced, or truncated since step 5"
ADD_FALLBACK = f'echo "{FALLBACK}" >> "$LOG"'
ROTATE = 'mv "$LOG" "$LOG.1"; '
FAIL_TAIL = 'printf "#!/bin/bash\\nexit 1\\n" > "$BIN/tail"; chmod 755 "$BIN/tail"'
LONG = 'head -c 500 /dev/zero | tr "\\0" x; echo'


def _during(tool, action, when="after"):
    """Run `action` while the block's `tool` reads, as a writer would."""
    real = shutil.which(tool)
    run = f'{real} "$@"; rc=$?\n'
    body = f'{action}\n{run}' if when == "before" else f'{run}{action}\n'
    return (f"cat > \"$BIN/{tool}\" <<'WRAP'\n#!/bin/bash\n{body}exit $rc\nWRAP\n"
            f'chmod 755 "$BIN/{tool}"')


@pytest.fixture
def step_9(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "stat").write_text(FAKE_STAT)
    (bindir / "stat").chmod(0o755)
    log = tmp_path / "err.log"
    sha = Path(shutil.which("sha256sum")).parent   # /sbin on macOS
    assert STEP_5_MARK.count(MHW_LOG_PATH) == 1
    mark = STEP_5_MARK.replace(MHW_LOG_PATH, str(log))

    def run(between, before="old line\nold line 2\n", baseline_ok=True, again=False,
            rerun=None):
        log.write_text(before)
        stub = ('mhw_check() { [ -z "${BASELINE_FAILS:-}" ]; }\n'
                + ("" if baseline_ok else "BASELINE_FAILS=1\n"))
        # A repeat of the block whose baseline is refused must not move the mark.
        repeat = "BASELINE_FAILS=1\n" + mark if again else ""
        script = stub + mark + between + "\n" + repeat
        if rerun is not None:
            script += STEP_9_LOG.rstrip() + "\n" + rerun + "\n"
        script += STEP_9_LOG.rstrip() + " && echo STEP_9_PASSED\n"
        env = {"PATH": f"{bindir}:/usr/bin:/bin:{sha}", "HOME": str(tmp_path),
               "LOG": str(log), "BIN": str(bindir)}
        return subprocess.run(["bash", "-c", script], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=60)
    return run


def _step_9_passed(r, note=False):
    assert r.returncode == 0, r.stderr
    assert "OK no Dask fallback" in r.stdout and "STEP_9_PASSED" in r.stdout
    assert "FAIL step 9" not in r.stderr
    assert (NOTE in r.stdout) is note


def _step_9_failed(r, why):
    assert "OK no Dask fallback" not in r.stdout and "STEP_9_PASSED" not in r.stdout
    assert NOTE not in r.stdout
    assert "FAIL step 9: " in r.stderr and why in r.stderr, r.stderr


# Appended: only what follows the mark counts, and there is no NOTE.
@pytest.mark.parametrize("between", [':', 'echo "worker booted" >> "$LOG"'])
def test_step_9_passes_an_appended_log_without_the_message(step_9, between):
    _step_9_passed(step_9(between))


def test_step_9_ignores_the_message_before_the_mark_of_an_appended_log(step_9):
    # An earlier fallback is not this maintenance's: only new lines count.
    _step_9_passed(step_9('echo "worker booted" >> "$LOG"', before=FALLBACK + "\n"))


def test_step_9_handles_an_empty_log_at_the_mark(step_9):
    # GNU head prints nothing for `-c 0`; BSD head refuses it, so stand in here.
    # A container run covers the real one.
    head = ("cat > \"$BIN/head\" <<'WRAP'\n#!/bin/bash\n"
            '[ "$1" = -c ] && [ "$(($2))" = 0 ] && exit 0\n'
            f'exec {shutil.which("head")} "$@"\nWRAP\n'
            'chmod 755 "$BIN/head"; ')
    _step_9_passed(step_9(head + 'echo "worker booted" >> "$LOG"', before=""))
    _step_9_failed(step_9(head + ADD_FALLBACK, before=""), "Dask fallback")


# Rotated, replaced, or truncated: the active log is scanned from its start.
# `{line}` is the command that writes the line under test into the log.
HOLE = 'python3 -c "import os; os.truncate(os.environ[\'LOG\'], 4096)"'
LOG_CHANGES = {
    "truncated in place": ': > "$LOG"; {line} >> "$LOG"',
    "truncated and shorter": 'echo x > "$LOG"; {line} >> "$LOG"',
    # Same inode, regrown past the mark: an offset alone would skip the start.
    "truncated and regrown": '{{ {line}; {long}; }} > "$LOG.tmp"; cat "$LOG.tmp" > "$LOG"; '
                             'unlink "$LOG.tmp"',
    "rewritten to the same size": 'head -c 21 /dev/zero | tr "\\0" y > "$LOG"; {line} >> "$LOG"',
    "rotated by rename": ROTATE + ': > "$LOG"; {line} >> "$LOG"',
    "rotated and regrown": ROTATE + '{{ {line}; {long}; }} >> "$LOG"',
    "replaced after unlink": 'unlink "$LOG"; : > "$LOG"; {line} >> "$LOG"',
    # copytruncate under a writer that keeps its offset: a hole, then new lines.
    "truncated under a writer": ': > "$LOG"; ' + HOLE + '; {line} >> "$LOG"',
}


@pytest.mark.parametrize("change", sorted(LOG_CHANGES))
def test_step_9_scans_the_active_log_after_any_log_change(step_9, change):
    template = LOG_CHANGES[change]
    clean = template.format(line='echo "worker booted"', long=LONG)
    hit = template.format(line=f'echo "{FALLBACK}"', long=LONG)
    _step_9_passed(step_9(clean), note=True)
    _step_9_failed(step_9(hit), "Dask fallback in err.log")


def test_step_9_passes_an_active_log_that_is_still_empty(step_9):
    _step_9_passed(step_9(': > "$LOG"'), note=True)
    _step_9_passed(step_9(ROTATE + ': > "$LOG"'), note=True)


@pytest.mark.parametrize("between", [
    # Rotated out, and the active log is clean: outside the gate, by the owner.
    ROTATE + ADD_FALLBACK.replace('"$LOG"', '"$LOG.1"') + '; echo booted > "$LOG"',
    ADD_FALLBACK + '; ' + ROTATE + 'echo booted > "$LOG"',
    # Truncated away: no longer in the active log either.
    ADD_FALLBACK + '; : > "$LOG"; echo booted >> "$LOG"',
])
def test_step_9_passes_with_the_note_when_the_message_left_the_active_log(step_9, between):
    r = step_9(between)
    _step_9_passed(r, note=True)
    assert "content no longer in it was not checked and is outside this gate" in r.stdout


def test_step_9_scans_a_copy_from_its_start(step_9):
    # A new inode holding the old lines: the whole file counts, so an old message
    # fails. It goes to R4 and is read by hand rather than assumed to be old.
    copy = ROTATE + 'cp "$LOG.1" "$LOG"; echo "worker booted" >> "$LOG"'
    _step_9_passed(step_9(copy), note=True)
    _step_9_failed(step_9(copy, before=FALLBACK + "\n"), "Dask fallback in err.log")


def test_step_9_sees_the_message_past_invalid_bytes(step_9):
    r = step_9(f'printf "\\xff\\xfe\\n%s\\n" "{FALLBACK}" >> "$LOG"')
    _step_9_failed(r, "Dask fallback in err.log")


# The fallback gate stays, in any position.
@pytest.mark.parametrize("between", [
    ADD_FALLBACK,
    f'printf "a\\n%s\\nb\\n" "{FALLBACK}" >> "$LOG"',
])
def test_step_9_fails_on_the_message_in_the_new_lines(step_9, between):
    _step_9_failed(step_9(between), "Dask fallback in err.log")


# During the scan.
@pytest.mark.parametrize("tool, when", [("tail", "before"), ("tail", "after"),
                                        ("head", "before"), ("head", "after")])
@pytest.mark.parametrize("action", [
    'echo "worker booted" >> "$LOG"',
    ROTATE + 'echo "worker booted" > "$LOG"',
    ': > "$LOG"',
])
def test_step_9_does_not_pass_a_log_that_changes_during_the_scan(step_9, tool, when, action):
    _step_9_failed(step_9(_during(tool, action, when)), "changed during the scan")


def test_step_9_catches_a_fallback_written_after_the_read_reached_eof(step_9):
    # The reviewed race: the message lands after `tail`, before the last check.
    r = step_9(_during("tail", ADD_FALLBACK))
    _step_9_failed(r, "changed during the scan")
    assert "Dask fallback in err.log" not in r.stderr


def test_step_9_rerun_finds_the_fallback_written_during_the_scan(step_9):
    r = step_9(_during("tail", ADD_FALLBACK), rerun='unlink "$BIN/tail"')
    _step_9_failed(r, "changed during the scan")
    assert "Dask fallback in err.log" in r.stderr


def test_step_9_rerun_passes_after_a_clean_line_during_the_scan(step_9):
    r = step_9(_during("tail", 'echo "worker booted" >> "$LOG"'), rerun='unlink "$BIN/tail"')
    assert r.stderr.count("FAIL step 9: ") == 1 and "changed during the scan" in r.stderr
    assert "STEP_9_PASSED" in r.stdout and NOTE not in r.stdout


def test_step_9_fails_on_a_fallback_read_during_the_scan(step_9):
    r = step_9(_during("tail", ADD_FALLBACK, when="before"))
    _step_9_failed(r, "Dask fallback in err.log")


# Read errors.
FAIL_HEAD = FAIL_TAIL.replace("tail", "head")
FAIL_SHA = FAIL_TAIL.replace("tail", "sha256sum")
# Installed after the mark: the first `stat` is the scan's, the second one fails.
FAIL_LAST_STAT = ("mv \"$BIN/stat\" \"$BIN/stat.real\"; cat > \"$BIN/stat\" <<'WRAP'\n#!/bin/bash\n"
                  'n=$(cat "$BIN/n" 2>/dev/null || echo 0); echo $((n + 1)) > "$BIN/n"\n'
                  '[ "$n" = 0 ] || exit 1\nexec "$BIN/stat.real" "$@"\nWRAP\n'
                  'chmod 755 "$BIN/stat"')


@pytest.mark.parametrize("between, why", [
    ('unlink "$LOG"', "cannot read"),
    ('unlink "$LOG"; mkdir "$LOG"', "cannot read"),
    (FAIL_TAIL, "cannot read"),
    (FAIL_HEAD, "cannot read"),
    (FAIL_SHA, "cannot read"),
    (FAIL_LAST_STAT, "cannot read"),
    (ROTATE + 'echo x > "$LOG"; ' + FAIL_TAIL, "cannot read"),
    ('unset mhw_log_id', "no err.log mark"),
    ('unset mhw_log_bytes', "no err.log mark"),
    ('unset mhw_log_head', "no err.log mark"),
    ('unset MHW_LOG', "no err.log mark"),
])
def test_step_9_fails_closed(step_9, between, why):
    _step_9_failed(step_9(between), why)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
def test_step_9_fails_closed_on_an_unreadable_log(step_9):
    _step_9_failed(step_9('chmod 000 "$LOG"'), "cannot read")


def test_step_9_has_no_mark_when_the_baseline_failed(step_9):
    _step_9_failed(step_9(':', baseline_ok=False), "no err.log mark")


def test_step_5_cannot_move_the_mark_past_a_fallback(step_9):
    r = step_9(ADD_FALLBACK, again=True)
    _step_9_failed(r, "Dask fallback in err.log")


def test_step_9_does_not_touch_the_log(step_9, tmp_path):
    log = tmp_path / "err.log"
    r = step_9('echo "worker booted" >> "$LOG"; stat -c "%d:%i %s %y" "$LOG" > "$BIN/seen"')
    _step_9_passed(r)
    st = log.stat()
    assert (tmp_path / "bin/seen").read_text().split() \
        == [f"{st.st_dev}:{st.st_ino}", str(st.st_size), str(st.st_mtime_ns)]
    assert log.read_text() == "old line\nold line 2\nworker booted\n"
    assert [f.name for f in tmp_path.iterdir() if f.name.startswith("err.log")] == ["err.log"]


def test_step_9_only_reads_the_log():
    code = "\n".join(_commands(STEP_9_LOG))
    assert not re.search(r"(^|\s)(mv|cp|rm|truncate|logrotate|tee|pm2|chmod|chown)\s", code)
    assert '> "$MHW_LOG"' not in code and '>> "$MHW_LOG"' not in code
    # Its only redirections send the failure lines to stderr.
    assert sorted(re.findall(r">+&?[^\s;]*", code)) == [">&2", ">&2"]


def test_step_9_does_not_depend_on_a_pipeline_status_to_pass():
    code = "\n".join(c for c in _commands(STEP_9_LOG))
    assert "set -euo pipefail" in code
    assert "| grep" not in code and '|| echo "OK' not in code
    # The search is apart from the read, so a failed read cannot look like no match.
    assert 'new=$(tail -c +"$from" "$MHW_LOG") || fail' in code
    # The last check comes after the read, so nothing between them can pass unseen.
    assert code.count("""stat -c '%d:%i %s %y' "$MHW_LOG\"""") == 2
    assert code.index("before=$(stat") < code.index("prefix=$(head") \
        < code.index("new=$(tail") < code.index("after=$(stat") < code.index('echo "OK no Dask')
    assert STEP_5_MARK.index('mhw_check "$D-mhw-before"') < STEP_5_MARK.index("mhw_log_id=")


def test_a_failed_step_9_check_cannot_count_as_done():
    flat = _flat(SHEET)
    assert "step 9 printed `OK no Dask fallback in the active err.log`, with or without its " \
           "`NOTE`, and the py311 suite passed its pin test." in flat
    assert "A problem the owner accepts under R4 is recorded as an exception, not as a pass." in flat
    assert "If the log check failed without finding the message, nothing is known about " \
           "the fallback" in flat
    assert "the check still did not pass." in flat
    assert "so step 9's log check fails and R4 applies." in flat
    assert "with its `NOTE` line if it printed one" in flat


def test_the_run_sheet_adapts_to_how_err_log_behaves():
    flat = _flat(TEXT)
    assert "must not change MHW's logging setup or how `err.log` behaves" in flat
    assert "Do not clear, rename, or reconfigure the log to make the check pass." in flat
    assert "Also say whether a restart appends" not in flat
    assert "step 9 does not depend on that" in flat
    # The MHW maintainer's gate was answered, through the owner, only for the
    # stops, starts, and smoke expectations; no append sign-off came back.
    assert "- [x] MHW maintainer: agree to stopping and starting" in TEXT


OWNER_SCOPE = ("只確認掃描時的 active MHW err.log；輪替到其他檔案、因而不在 active log 的舊內容"
               "不屬於本 gate 範圍。")


def _unbroken(text):
    # Wrapping joins the Chinese quote with spaces that it does not have.
    return re.sub(r"(?<=[^\x00-\x7f]) (?=[^\x00-\x7f])", "", _flat(text))


def test_ok_with_the_note_passes_within_the_owners_scope():
    flat = _unbroken(SHEET)
    assert OWNER_SCOPE.replace(" ", "") in flat.replace(" ", "")
    assert "`OK` with the `NOTE` passes step 9." in flat
    assert "It asks for no search of rotated files and no further decision." in flat
    assert "`OK` with the `NOTE` meets this condition within the owner's scope" in flat
    assert "`OK` with the `NOTE` is a pass, not a problem, and does not come here." in flat
    assert "- [x] Owner decision on step 9's scope, 2026-11-02" in SHEET
    # Still a read of the active log only, and it says so.
    assert "Lines that are no longer in it were not checked" in flat
    assert "covers the active log only, not content rotated out of it" in flat


def test_nothing_claims_the_rotated_content_was_checked_or_leaves_the_note_open():
    flat = _flat(SHEET)
    assert "new lines of err.log" not in flat
    note = re.search(r'note="(NOTE [^"]*)"', STEP_9_LOG).group(1)
    assert "was not checked" in note and "outside this gate" in note
    for action in ("check the rotated", "read the rotated", "owner decides", "must", "follow R4"):
        assert action not in note, action
    for wrong in ("`NOTE` is an exception", "`NOTE` goes to R4", "`NOTE` needs", "`NOTE` requires",
                  "rotated content was checked", "rotated files were checked"):
        assert wrong not in flat, wrong


def test_checklist_after_the_2026_11_03_window():
    items = _checklist()
    ticked = [i.split(":")[0].split(",")[0] for i in items if i.startswith("- [x] ")]
    assert len(ticked) == 21, ticked
    assert sum(i.startswith("- [ ] ") for i in items) == 0
    assert "Owner decision on step 9's scope" in " ".join(ticked)
    flat = _flat(SHEET)
    assert "neither the window nor any gate below" in flat
    assert "no window is set yet" not in flat
    assert "append" not in " ".join(i for i in items if "MHW maintainer" in i)


# --- The 2026-11-03 maintenance record and its evidence ------------------------

MAINT_DIR = DOC.parent / "maintenance"
MAINT_DOC = MAINT_DIR / "2026-11-03_vm24_py311_zarr.md"
MAINT_SUMS = MAINT_DIR / "2026-11-03_vm24_py311_zarr.sha256"
D_DIR = "/home/odbadmin/tmp/zarr-align-20261028T103416"


def test_maintenance_record_says_what_ran_and_what_it_was_not():
    record = _flat(_section("### Maintenance record (2026-11-03)"))
    for must in ("Every step passed, and no Recovery branch ran.",
                 "the shared py311 Zarr alignment from 2.18.6 to 2.18.7",
                 "the v0.3.2 runtime deployment, a TPXO10 runtime release, or a test of the "
                 "rollback",
                 "`OK apply: zarr 2.18.6 -> 2.18.7, no other package changed, pip check "
                 "unchanged`",
                 "`OK services started`",
                 "`OK no Dask fallback in the active err.log`, without a `NOTE`",
                 "no content rotated out of it was checked",
                 "574 passed, 0 skipped, 2 warnings",
                 "estimated rather than measured",
                 "`dev_tpxo10/maintenance/2026-11-03_vm24_py311_zarr.md`"):
        assert must in record, must
    status = _flat(TEXT[TEXT.index("## Py311 Zarr alignment"):
                        TEXT.index("### Isolated validation")])
    assert ("This was the shared py311 Zarr alignment only: it was not the v0.3.2 runtime "
            "deployment, not a TPXO10 runtime release, and not a test of the rollback.") in status
    # The Zarr maintenance was not the release; the release is recorded on its own.
    head = _flat(TEXT[:TEXT.index("## Current Production Layout")])
    assert "tag `v0.3.2` created 2026-11-03" in head
    assert "This was not a release and not a runtime deployment" in head
    assert _flat(TEXT[TEXT.index("### Recovery"):]).startswith(
        "### Recovery Status: none of these branches has run on VM24")


def test_maintenance_evidence_hash_list_is_well_formed_and_consistent():
    lines = MAINT_SUMS.read_text().splitlines()
    assert len(lines) == 42
    sums = {}
    for line in lines:
        m = re.fullmatch(r"([0-9a-f]{64})  (/home/odbadmin/tmp/(?:zarr-align-20261028T103416"
                         r"(?:-smoke|-mhw-before|-mhw-after)?|zarr-run-20261103)/\S+)", line)
        assert m, line
        sums[m.group(2)] = m.group(1)
    # The saved wheels are the ones preflight A pins.
    pins = dict((p, h) for h, p in re.findall(r"^([0-9a-f]{64})  (wheels/\S+)$", TEXT, re.M))
    for wheel, pinned in pins.items():
        assert sums[f"{D_DIR}/{wheel}"] == pinned, wheel
    assert sums[f"{D_DIR}/freeze-pre-apply.txt"] == sums[f"{D_DIR}/freeze-before.txt"]
    assert sums[f"{D_DIR}/freeze-after.txt"] != sums[f"{D_DIR}/freeze-before.txt"]
    assert sums[f"{D_DIR}/pip-check-after.txt"] == sums[f"{D_DIR}/pip-check-before.txt"]
    for name in ("openapi.json", "swagger.html", "point.json", "missing.json"):
        assert sums[f"{D_DIR}-mhw-after/{name}"] == sums[f"{D_DIR}-mhw-before/{name}"], name
    assert f"{D_DIR}/applied" in sums and f"{D_DIR}/prepared" in sums


def test_maintenance_evidence_doc_keeps_its_limits():
    flat = _flat(MAINT_DOC.read_text())
    for must in ("It is not the v0.3.2 runtime deployment.",
                 "It is not a TPXO10 runtime release.",
                 "It is not a validation of the production rollback.",
                 "Every step passed, and no \"Recovery\" branch ran.",
                 "## API downtime (estimated, not measured)",
                 "Result: `574 passed, 2 warnings`, which is 0 skipped and exit 0.",
                 "The two warnings are the known ones",
                 "the check covers only the active `err.log` at the scan",
                 "Not independently verified: - the API downtime, which is an estimate;",
                 "the MHW maintainer is the owner",
                 "not a formal GitHub review: PR #7 has no review on GitHub",
                 "Do not delete it: a rollback depends on",
                 "This PR cleans nothing"):
        assert must in flat, must
    # The appendix is the suite script whose hash it states.
    import hashlib
    text = MAINT_DOC.read_text()
    appendix = text[text.index("## Appendix: `09b_py311_suite.sh`"):]
    stated = re.search(r"sha256 `([0-9a-f]{64})`", appendix).group(1)
    body = re.search(r"```text\n(.*?)```", appendix, flags=re.S).group(1)
    assert hashlib.sha256(body.encode()).hexdigest() == stated
    assert f"{stated}  /home/odbadmin/tmp/zarr-run-20261103/09b_py311_suite.sh" \
        in MAINT_SUMS.read_text()


def test_approved_maintenance_acts_on_production_but_rehearsals_use_dummy_apps():
    items = _checklist()
    mhw = next(i for i in items if i.startswith("- [x] MHW maintainer: agree to stopping"))
    assert ("Maintenance: in the window the owner approved, PM2 stops and starts the real "
            "production apps `mhwapi`, `dask-worker`, and `dask-scheduler`, and the approved "
            "smoke checks verify them.") in mhw
    assert ("Rehearsals and tests: dummy apps under an isolated `PM2_HOME` only; they never "
            "act on the production apps.") in mhw
    flat = _flat(TEXT)
    # The old wording put the rehearsal rule inside the maintenance sign-off.
    for vague in ("never run against the real apps", "It has never run against the real `mhwapi`"):
        assert vague not in flat, vague
    smoke = _flat(_section("### MHW post-start smoke"))
    assert "The rehearsal ran it only against a dummy app under a bash launcher" in smoke
    assert "in that approved window, step 8 started the real `mhwapi` this way" in smoke
    # The rehearsal rules themselves stay as strict as before.
    pm2 = _flat(_section("## PM2 environment validation"))
    assert ("Validate this with an isolated PM2 daemon and a dummy app, never with the "
            "production daemon or the `tide` entry") in pm2
    assert "Never start it through PM2 or the `tide` entry, which is the production app." in flat


def test_maintenance_record_and_evidence_hold_no_secrets():
    for path in (DOC, MAINT_DOC, MAINT_SUMS):
        text = path.read_text()
        assert "-----BEGIN" not in text, path
        assert "app.pm2.io" not in text, path
        assert not re.search(r"(?i)\b(password|passwd|token|secret)\s*[=:]\s*\S", text), path


# --- v0.3.2 release step 2: the 2026-11-03 py311 suite of ef780ea -------------

V032_SUITE = DOC.parent / "validation" / "2026-11-03_v032_py311_suite.md"


def _rollout_items():
    part = TEXT[TEXT.index("### Outstanding rollout checks"):TEXT.index("### Validation record")]
    return [" ".join(i.split()) for i in re.findall(r"^- \[[ x]\] .*?(?=^- \[|\Z)", part,
                                                    flags=re.S | re.M)]


def test_v032_py311_suite_ticks_only_the_test_run():
    items = _rollout_items()
    suite = [i for i in items if i.startswith("- [x] py311 test suite in a separate VM24 checkout")]
    assert len(suite) == 1
    for must in ("for the v0.3.2 merge commit `ef780ea`",
                 "**Green on 2026-11-03:** 164 passed, 0 failed, 0 skipped, and the 2 known "
                 "warnings, exit 0.",
                 "`ef780eaca174cb54b790d488c7854d828b56e48e`",
                 "`TIDE_DASK_DISABLE=1`",
                 "`dev_tpxo10/validation/2026-11-03_v032_py311_suite.md`",
                 "is a different commit and does not count for this item",
                 "It authorizes no deployment and checks no other item."):
        assert must in suite[0], must
    # The suite item checked nothing else; the deployment authorization was
    # ticked later with the owner's own answer.
    auth = [i for i in items if i.startswith("- [x] Owner authorization for the production "
                                             "deployment (step 4).")]
    assert len(auth) == 1 and "Answer: on 2026-11-03, after PR #9 was merged" in auth[0]
    assert sum(i.startswith("- [ ] ") for i in items) == 0
    head = _flat(TEXT[:TEXT.index("## Current Production Layout")])
    assert "tag `v0.3.2` created 2026-11-03" in head
    record = _flat(TEXT[TEXT.index("### Validation record"):TEXT.index("## Production deployment")])
    assert "**py311 suite, 2026-10-27: not green.**" in record
    assert "**py311 suite rerun, 2026-11-03: green.**" in record


def test_v032_py311_suite_evidence_states_target_command_and_limits():
    text = V032_SUITE.read_text()
    flat = _flat(text)
    for must in ("`ef780eaca174cb54b790d488c7854d828b56e48e` (PR #2)",
                 "**164 passed, 0 failed, 0 skipped, 2 warnings, exit 0.**",
                 "TIDE_DASK_DISABLE=1 /home/odbadmin/.pyenv/versions/py311/bin/python -m pytest -rs",
                 "zarr 2.18.7, numcodecs 0.15.1, numpy 2.2.4",
                 "Nothing was installed or upgraded.",
                 "printed 0 entries for both stores",
                 "It is not the production deployment.",
                 "It is not the owner's authorization for the deployment (step 4).",
                 "It does not validate the rollback.",
                 "`e84b29cad23238e821cbf4930e6493a97a36fe14429cd57d8e36aa0b72122250`"):
        assert must in flat, must
    # The appendix is the script whose hash it states, and that script only
    # reads, links, and tests.
    import hashlib
    appendix = text[text.index("## Appendix: the script that ran"):]
    stated = re.search(r"sha256 is\s+`([0-9a-f]{64})`", appendix).group(1)
    body = re.search(r"```text\n(.*?)```", appendix, flags=re.S).group(1)
    assert hashlib.sha256(body.encode()).hexdigest() == stated
    assert 'TIDE_DASK_DISABLE=1 "$PY" -m pytest -rs' in body
    for forbidden in ("pip install", "uv ", "pm2 ", "sudo", "systemctl", "rm ",
                      "tide_tpxo10_atlas_v2/conf", "cp "):
        assert forbidden not in body, forbidden
    assert "-----BEGIN" not in text
    assert not re.search(r"(?i)\b(password|passwd|token|secret)\s*[=:]\s*\S", text)


# --- v0.3.2 release step 5: the 2026-11-03 production deployment ---------------

DEPLOY_DIR = DOC.parent / "deployment"
DEPLOY_DOC = DEPLOY_DIR / "2026-11-03_v032_production.md"
DEPLOY_SUMS = DEPLOY_DIR / "2026-11-03_v032_production.sha256"
REMOVAL_DOC = DEPLOY_DIR / "2026-11-09_tide_dask_client_removal.md"
REMOVAL_SUMS = DEPLOY_DIR / "2026-11-09_tide_dask_client_removal.sha256"


def test_v032_deployment_record_meets_every_completion_condition():
    record = _flat(_section("### v0.3.2 production deployment record"))
    for must in ("every completion condition under \"Restart and post-deploy checks\" held. "
                 "No `restore` or recovery was needed.",
                 "printed `OK deploy`",
                 "`OK restart: tide pid 611259 -> 716011, restarts 2 -> 3, stable 10s`",
                 "then, in the same chain, `PASS prod: HTTP 200 from port 443`",
                 "no `Dask client connection failed` in the `tide` log since the restart",
                 "2 `Client-tideapi-*` entries for 2 Gunicorn workers",
                 "every non-manifest runtime file unchanged",
                 "both manifest files equal to `ef780ea`",
                 "`WORK=/home/odbadmin/tmp/tide-v0.3.2-deploy-20261103` holds the backups",
                 "the production rollback has not been exercised",
                 "this operation did not create a tag; the owner created `v0.3.2` separately later on 2026-11-03"):
        assert must in record, must
    # This section records the historical v0.3.2 deployment; current runtime
    # state is asserted separately by the Dask-client-removal test below.
    head = _flat(TEXT[:TEXT.index("## Shared Dask TLS")])
    assert "runtime manifest deployed to production on 2026-11-03" in head
    assert "v0.3.2 (PR #2, merge commit `ef780ea`)" in head
    for stale in ("Not tagged and not deployed", "are not deployed yet", "pending deployment",
                  "currently on VM24 still has the `uv run`", "What VM24 runs now"):
        assert stale not in _flat(TEXT), stale
    rollback = _flat(_section("## Rollback"))
    assert rollback.startswith("## Rollback Status: **rollback components validated (2026-10-27); "
                               "production rollback not exercised.**")
    assert ("Previously tagged releases: v0.3.1 and v0.3.2 "
            "(tag `v0.3.2` created 2026-11-03).") in head


def test_dask_client_removal_rollout_is_scoped_and_records_deployment():
    head = _flat(TEXT[:TEXT.index("## Current Production Layout")])
    assert "PR #11" in head and "deployed to production on 2026-11-09" in head
    assert "v0.3.3 / API v1.1.0 (Tide Dask-client removal;" in head
    layout = _flat(TEXT[TEXT.index("## Current Production Layout"):
                        TEXT.index("## Shared Dask TLS")])
    assert "Dask-client-removal runtime manifest from PR #11" in layout
    assert "was deployed on 2026-11-09" in layout
    assert "has not been deployed" not in layout
    assert "is designated v0.3.3 / API v1.1.0" in layout

    rollout = _flat(TEXT[TEXT.index("## Tide Dask-client removal rollout"):
                         TEXT.index("## Production deployment procedure (v0.3.2 historical)")])
    for must in (
        "PR #11; merged and deployed 2026-11-09",
        "f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8",
        "API version remains v1.1.0",
        "deployed to `/home/odbadmin/python/tide_tpxo10_atlas_v2` on 2026-11-09",
        "retire the `tide-client` identity",
        "After the recent Ubuntu/security updates, take a fresh read-only baseline",
        "earlier October/November preflight records do not substitute",
        "Do not run `pip install`, `uv sync`, or any dependency operation on VM24",
        "No root quiescence check or stop-first Zarr maintenance was needed",
        "without `TIDE_DASK_DISABLE`",
        "The canary must add none",
        "`conf/start_app.sh`",
        "`tide_app.py`",
        "`src/dask_client_manager.py`",
        "This rollout restarts only `tide`",
        "no `Client-tideapi-*` entries after the Tide restart",
        "shared py311 package freeze is unchanged",
        "the v0.3.2 work directory was not reused",
        "The owner authorized this production change on 2026-11-09",
        "The historical v0.3.2 `WORK` is not a valid restore source",
        "The owner may assign a release version/tag separately",
    ):
        assert must in rollout, must

    old = _flat(TEXT[TEXT.index("## Production deployment procedure (v0.3.2 historical)"):])
    assert "retained as evidence, not for the Dask-client-removal rollout below" in old
    assert "Deployment manifest for v0.3.2 (runtime files only)" in old
    assert "`conf/start_app.sh`" in old and "`src/dask_client_manager.py`" in old


V036_DOC = DEPLOY_DIR / "2026-12-30_v036_query_time.md"
V036_SUMS = DEPLOY_DIR / "2026-12-30_v036_query_time.sha256"
V036, V035 = "8b8b401077d7a89882b02f15c4ad65b20013b182", "4ec98e01d32760527e5fcdf416941e2256619deb"
V036_WORK = "/home/odbadmin/tmp/tide-v036-deploy-20261230T075258"


def test_v036_release_status_is_current_in_maintainer_docs():
    changelog = (DOC.parents[1] / "change_log.md").read_text()
    agents = (DOC.parents[1] / "AGENTS.md").read_text()
    workspace = (DOC.parent / "README.md").read_text()

    assert "#### ver 0.3.3 / API v1.1.0 (production deployed 2026-11-09)" in changelog
    assert "#### ver 0.3.4 / API v1.1.0 (production deployed 2026-12-28)" in changelog
    assert "#### ver 0.3.5 / API v1.1.0 (production deployed 2026-12-29)" in changelog
    assert "#### ver 0.3.6 / API v1.1.0 (production deployed 2026-12-30)" in changelog
    assert "production runtime is v0.3.6 / API v1.1.0, deployed on 2026-12-30 from `8b8b401`" in _flat(agents)
    assert "recovery target is v0.3.5 (`4ec98e0`)" in _flat(agents)
    assert "v0.3.3 (deployed on 2026-11-09)" in _flat(agents)
    assert "production now runs v0.3.6 / API v1.1.0" in workspace
    head = _flat(TEXT[:TEXT.index("## Current Production Layout")])
    assert f"merge commit `{V036}`): deployed to production on 2026-12-30" in head
    layout = _flat(TEXT[TEXT.index("## Current Production Layout"):TEXT.index("## Cutover Summary")])
    assert "Code: v0.3.6 since 2026-12-30, commit `8b8b401`" in layout
    for text in (changelog, agents, workspace, TEXT):
        assert not re.search(r"not (yet deployed|deployed yet)", _flat(text))
    assert "Deployment to VM24 is not part of this workspace" not in workspace


def _v036_section():
    return TEXT[TEXT.index("## v0.3.6 rollout"):TEXT.index("## v0.3.5 rollout")]


def test_v036_recovery_is_the_valid_one_and_has_what_it_needs():
    section = _flat(_v036_section())
    assert V036 in section and f"WORK={V036_WORK}" in section and V036_DOC.name in section
    assert f"OLD_SHA={V035}" in section
    manifest = subprocess.run(["bash", str(DOC.parents[1] / "conf" / "replace_runtime_files.sh"), "manifest"],
                              check=True, capture_output=True, text=True).stdout.split()
    assert len(manifest) == 6 and {f"{V036_WORK}/backup/{f}" for f in manifest} <= set(_v036_sums())
    for older in ("## v0.3.5 rollout", "## v0.3.4 rollout"):    # their own recovery sections are history
        assert 'see "v0.3.6 recovery".' in _flat(TEXT[TEXT.index(older):][:1500]), older


def test_the_hidy_proxy_is_checked_only_for_what_hidy_uses():
    section = _v036_section()
    hidy = _flat(section[section.index("**Hidy proxy.**"):section.index("**Expected in the nginx error log**")])
    assert "only `/api/tide` is checked through it" in hidy
    for query in ("a fixed time", "a time range", "no `start`"):
        assert f"| {query}" in hidy, query
    assert ("Check `/api/tide/forecast`, `/api/tide/const`, and OpenAPI directly on 443, "
            "where nothing asked for above is relaxed.") in hidy
    assert "Do not count that as a pass" in hidy
    assert "same four Tide queries" not in section


def test_the_open_descriptor_of_the_purge_tool_is_left_for_later():
    items = _flat(TEXT[TEXT.index("## Open Operational Items"):])
    [item] = [i for i in items.split(" - ") if i.startswith("`conf/tide_cache_purge.py`")]
    assert "**Not fixed; for a later change.**" in item and "`finally`" in item
    record = _flat(V036_DOC.read_text())
    assert "VM24's error message was not kept, so the cause there is inferred, not recorded" in record
    assert "The tool was not changed." in record
    # The deployed tool: the hash in the runbook is still that of the file.
    tool = (DOC.parents[1] / "conf" / "tide_cache_purge.py").read_bytes()
    assert hashlib.sha256(tool).hexdigest() in _v036_section()


def test_agents_does_not_send_every_failure_to_recovery():
    agents = _flat((DOC.parents[1] / "AGENTS.md").read_text())
    rules = agents[agents.index("decides about a failure:"):agents.index("If `recover` refuses or fails")].split(" - ")[1:]
    assert len(rules) == 5
    assert "no `recover`" in rules[0] and "run `recover` with the same `WORK`" in rules[2]
    assert "no `NEXT` line" in rules[1] and "unknown" in rules[1] and "no `recover`" in rules[1]
    assert "purge or `checks cache`" in rules[3] and "do not switch versions" in rules[3]
    assert "new authorization" in rules[4]


def _v036_sums():
    sums = {}
    for line in V036_SUMS.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (/home/odbadmin/(?:tmp/tide-v036-|python/tide_tpxo10_atlas_v2/)\S+)", line)
        assert match and match.group(2) not in sums, line
        sums[match.group(2)] = match.group(1)
    return sums


def test_v036_evidence_agrees_with_its_hash_list():
    text, sums = V036_DOC.read_text(), _v036_sums()
    assert f"lists {len(sums)} files" in _flat(text)
    rows = dict((f, (before, after)) for f, before, after in
                re.findall(r"^\| `(\S+\.py)` \| `([0-9a-f]{64})` \| `([0-9a-f]{64})` \|$", text, flags=re.M))
    assert set(rows) == {"src/model_utils.py", "src/tide_forecast.py", "tide_app.py"}
    earlier = (DEPLOY_DIR / "2026-12-29_v035_longitude.md").read_text()
    for f, (before, after) in rows.items():
        assert sums[f"{V036_WORK}/backup/{f}"] == before
        assert sums[f"/home/odbadmin/python/tide_tpxo10_atlas_v2/{f}"] == after != before
        assert f == "src/model_utils.py" or f"| `{before}` |" in earlier    # what v0.3.5 put there
    run = "/home/odbadmin/tmp/tide-v036-run"
    before, after = (sums[f"{run}-closed/steps.{when}-close.log"] for when in ("before", "after"))
    assert before != after
    for name in (f"{run}/SHA256SUMS", f"{run}-closed/SHA256SUMS.final"):
        assert f"`{sums[name]}`" in text, name
    assert not re.search(r"-----BEGIN|(?i:\b(password|passwd|token|secret)\s*[=:]\s*\S)", text)


def test_v036_evidence_keeps_its_limits():
    flat = _flat(V036_DOC.read_text())
    for must in (
        V036, V035, "1855 passed, 0 failed, 0 skipped",
        "reused, not run again at `8b8b401`",
        "ten runs planned: not completed.",
        "What users of the public HTTPS frontend experienced was not measured directly.",
        "never got as far as an HTTP reply",
        "`RESULT hidy checks=15 failures=1`", "`NOT VERIFIED`",
        "so whether it was refused then is not known",
        "not its user interface",
        "nginx's error log was not looked at.",
        "`recover` has been rehearsed with dummy apps, never run in production.",
        "No recovery ran. No tag was created.",
    ):
        assert must in flat, must
    for endpoint in ("`/api/tide/forecast`", "`/api/tide/const`", "OpenAPI"):
        assert f"| {endpoint} | PASS | HTTP 400 | not used by Hidy |" in flat, endpoint


def test_dask_client_removal_deployment_evidence_is_complete_and_pinned():
    evidence = REMOVAL_DOC.read_text()
    flat = _flat(evidence)
    for must in (
        "# Tide Dask-client removal deployment, 2026-11-09",
        "f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8",
        "564 passed, 0 skipped, 2 warnings",
        "Python 3.11.4, Zarr 2.18.7, NumPy 2.2.4",
        "canary added no Tide Dask client",
        "One initial observer query failed because its callback parameter did not match the keyword Dask supplied.",
        "The failed query submitted no task and did not change service state.",
        "A fresh scheduler client-list read showed **zero** `Client-tideapi-*` entries",
        "/home/odbadmin/tmp/tide-dask-remove-deploy-20261109T170010",
        "Tide restart changed PID 716011 to 1044542 and restart count 3 to 4",
        "No new release version or tag was assigned",
        "credential retirement is a separate host-level decision",
    ):
        assert must in flat, must

    expected = {
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-main.bundle": "ef895d27d96a0101768974631e81609ddf6f9982143cfd98ef21dfe2e812727f",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-pytest-20261109T165017/pytest.log": "b2b61015c9541e351b6786e87dc8602c56bfa6f26e11f1c73f97a565b44e6889",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-canary.64oH1i": "d440864d5a421d3224b0bd94dfe3b126b6c98ad91811c36e101bbd9d130dd4bf",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-smoke/20261109T165604-same-tLixd7/canary.json": "8a3491e0f8525a0719283e23b76fb5d90de9e507376624c20b7d3efa9b897266",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-smoke/20261109T165604-same-tLixd7/prod.json": "8a3491e0f8525a0719283e23b76fb5d90de9e507376624c20b7d3efa9b897266",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-smoke/20261109T170021-prod-HXy4r8/prod.json": "8a3491e0f8525a0719283e23b76fb5d90de9e507376624c20b7d3efa9b897266",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-logdelta.9A4OZp": "e476fbcacf005aac5171ddb50e8eb459b4d03b8379e622e8cf8ab224016f03aa",
        "/home/odbadmin/tmp/tide-dask-remove-scratch-rehearsal-20261109T165827.log": "7effc820214592298770dea8748354d34ddfca723c22eea6c011af2a595d4738",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-py311-freeze-before.txt": "41388e8336b30f40e8e61f160c338deabe2b7c5ea52b18115cf307ceed903eb3",
        "/home/odbadmin/tmp/tide-dask-remove-f9c1e47f14f3048a5a04d117c4cb8c05943bc5f8-py311-freeze-after.txt": "41388e8336b30f40e8e61f160c338deabe2b7c5ea52b18115cf307ceed903eb3",
        "/home/odbadmin/tmp/tide-dask-remove-deploy-20261109T170010/backup.sha256": "047cf4da03caad37fe82dec209ee186854e931b04166d46733a20ad6650ebe95",
    }
    actual = {}
    for line in REMOVAL_SUMS.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (/home/odbadmin/tmp/\S+)", line)
        assert match, line
        actual[match.group(2)] = match.group(1)
    assert actual == expected
    assert "-----BEGIN" not in evidence
    assert not re.search(r"(?i)\b(password|passwd|token|secret)\s*[=:]\s*\S", evidence)

    changelog = (DOC.parents[1] / "change_log.md").read_text()
    assert "ver 0.3.3 / API v1.1.0 (production deployed 2026-11-09)" in changelog


def test_v032_deployment_evidence_is_consistent_and_scoped():
    flat = _flat(DEPLOY_DOC.read_text())
    for must in ("Every completion condition held, and no `restore` or recovery ran.",
                 "This deployment operation did not create a tag. The owner created tag `v0.3.2` separately after deployment on 2026-11-03.",
                 "It is not a production rollback drill.",
                 "No password was involved, and no root was used.",
                 "`Dask client connection failed` lines since the restart: **0**.",
                 "No runbook check failed.",
                 "the backups that `restore` needs. Keep it.",
                 "Nothing was cleaned."):
        assert must in flat, must
    sums = {}
    for line in DEPLOY_SUMS.read_text().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (/home/odbadmin/(?:tmp/tide-v0\.3\.2-|python/"
                         r"tide_tpxo10_atlas_v2/)\S+)", line)
        assert m, line
        sums[m.group(2)] = m.group(1)
    assert len(sums) == 8
    work = "/home/odbadmin/tmp/tide-v0.3.2-deploy-20261103"
    rel = "/home/odbadmin/python/tide_tpxo10_atlas_v2"
    # Before and after hashes in the doc agree with the list: backups are the
    # hot patch, the release now holds ef780ea's files.
    for f, before, after in (("conf/start_app.sh", "8ee7b44d", "c96af310"),
                             ("src/dask_client_manager.py", "d74c6690", "a8fc7a05")):
        assert sums[f"{work}/backup/{f}"].startswith(before), f
        assert sums[f"{rel}/{f}"].startswith(after), f
        assert f"`{sums[f'{work}/backup/{f}']}` | `{sums[f'{rel}/{f}']}`" in flat, f
    text = DEPLOY_DOC.read_text() + DEPLOY_SUMS.read_text()
    assert "-----BEGIN" not in text and "app.pm2.io" not in text
    assert not re.search(r"(?i)\b(password|passwd|token|secret)\s*[=:]\s*\S", text)
