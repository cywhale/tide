"""conf/tide_cache_purge.py on made-up cache files in nginx's format. Nothing
here is a real cache: every test works in its own temporary directory."""
import hashlib
import importlib.util
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "conf" / "tide_cache_purge.py"
spec = importlib.util.spec_from_file_location("tide_cache_purge", SCRIPT)
purge = importlib.util.module_from_spec(spec)
dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True     # leave no conf/__pycache__
spec.loader.exec_module(purge)
sys.dont_write_bytecode = dont_write

# The purge starts at this fixed time and every file gets an explicit one: Linux
# may stamp a new file some milliseconds behind time.time().
STARTED = 1_800_000_000 * 10**9     # ns
BEFORE, AFTER = STARTED - 100 * 10**9, STARTED + 10**9

HOST = "eco.odb.ntu.edu.tw"
TIDE = [HOST + path for path in (
    "/api/tide", "/api/tide?lon0=1&lat0=2", "/api/tide?lon0=1&start=2026-12-29T06:10:00.000Z&append=z,u,v",
    "/api/tide/forecast", "/api/tide/forecast?lon=1")] + [
    HOST.upper() + "/api/tide?a=1", HOST + ":443/api/tide?a=2"]
KEPT = [HOST + path for path in (
    "/api/tide/const?lon=1", "/api/tide/constx", "/api/tidewater?x=1", "/api/tide_v2", "/api/tide/forecasts?x",
    "/api/tide/forecast/x", "/api/swagger/tide", "/api/swagger/tide/openapi.json", "/api/mhw?u=/api/tide?x",
    f"/api/ghrsst?next={HOST}/api/tide", "/api/woa23?x=1", "/x/api/tide?x")]
OTHER = ["other.example/api/tide?x=1", "192.0.2.1/api/tide/forecast", HOST + "./api/tide", HOST + "//api/tide?x=1",
         HOST + "/api/%74ide?x=1", HOST + "/api/x/../tide?x=1", HOST + "/api/tide/?x=1"]


def put(cache, key, body=b'{"z":[1]}', name=None, version=5, header_start=None, body_start=None, written=BEFORE):
    key = key.encode()
    name = name or hashlib.md5(key).hexdigest()
    path = cache / name[-1] / name[-3:-1] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    reply = b"HTTP/1.1 200 OK\r\n\r\n"
    end = 343 + len(key)
    head = struct.pack("=QqqqqqIHHHB", version, 1 << 40, 0, 0, -1, STARTED // 10**9, 0, 0,
                       end if header_start is None else header_start,
                       end + len(reply) if body_start is None else body_start, 0).ljust(336, b"\0")
    path.write_bytes(head + b"\nKEY: " + key + b"\n" + reply + body)
    os.utime(path, ns=(written, written))
    return path


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    path.mkdir(mode=0o700)
    monkeypatch.setattr(purge, "CACHE", str(path))
    monkeypatch.setattr(purge, "time", SimpleNamespace(time=lambda: STARTED / 1e9))     # in that module only
    return path


def files(cache):
    return {p for p in cache.rglob("*") if p.is_file() or p.is_symlink()}


def test_only_the_two_endpoints_are_removed(cache, capsys):
    gone = {put(cache, key) for key in TIDE}
    kept = {put(cache, key) for key in KEPT}
    kept.add(put(cache, HOST + "/api/mhw?b=1", body=f"\nKEY: {TIDE[0]}\n".encode() * 3))
    assert purge.main(["preview"]) == 0 and files(cache) == gone | kept
    out = capsys.readouterr().out
    assert "5  /api/tide\n" in out and "2  /api/tide/forecast\n" in out and "would remove 7;" in out
    assert not any(text in out for text in ("lon", "append", "?", "const"))
    assert purge.main(["purge"]) == 0 and files(cache) == kept
    assert "OK purge: removed 7; 0 are new" in capsys.readouterr().out
    assert purge.main(["purge"]) == 0
    assert "OK purge: removed 0;" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["preview", "purge"])
@pytest.mark.parametrize("key", OTHER)
def test_an_unconfirmed_tide_key_stops_both_modes(cache, capsys, key, mode):
    before = {put(cache, TIDE[1]), put(cache, key)}
    assert purge.main([mode]) == 3 and files(cache) == before
    out, err = capsys.readouterr()
    assert "1  Tide entries under another host" in out and "OK" not in out
    assert "need confirming" in err and "nothing was removed" in err and "x=1" not in out + err


def test_an_unconfirmed_key_after_a_good_preview_stops_the_purge(cache, capsys):
    good = put(cache, TIDE[1])
    assert purge.main(["preview"]) == 0
    put(cache, OTHER[0])
    assert purge.main(["purge"]) == 3 and good.exists()
    assert "nothing was removed" in capsys.readouterr().err


def bad_md5(cache, tmp):
    put(cache, TIDE[0], name="0" * 32)


def bad_directory(cache, tmp):
    path = put(cache, TIDE[0])
    (cache / "e" / "ee").mkdir(parents=True)
    path.rename(cache / "e" / "ee" / path.name)


def bad_version(cache, tmp):
    put(cache, KEPT[0], version=6)


def truncated(cache, tmp):
    path = put(cache, KEPT[0])
    path.write_bytes(path.read_bytes()[:100])


def key_past_the_end(cache, tmp):
    put(cache, KEPT[0], header_start=9000, body_start=9100)


def body_past_the_end(cache, tmp):
    put(cache, KEPT[0], body_start=9000)


def body_before_the_key_ends(cache, tmp):
    put(cache, KEPT[0], body_start=350)


def empty_key(cache, tmp):
    put(cache, KEPT[0], header_start=342)


def key_without_its_end(cache, tmp):
    put(cache, TIDE[0], header_start=343 + 5)


def link_to_a_file(cache, tmp):
    path = put(cache, TIDE[2])
    path.rename(tmp / "outside")
    path.symlink_to(tmp / "outside")


def link_to_a_directory(cache, tmp):
    (tmp / "out").mkdir()
    (cache / "a").symlink_to(tmp / "out")


def fifo(cache, tmp):
    path = put(cache, TIDE[2])
    path.unlink()
    os.mkfifo(path)


def unreadable_file(cache, tmp):
    put(cache, KEPT[0]).chmod(0)


def unreadable_directory(cache, tmp):
    put(cache, KEPT[0]).parent.chmod(0)


def unknown_directory(cache, tmp):
    (cache / "lost+found").mkdir()


def writable_by_others(cache, tmp):
    cache.chmod(0o777)


@pytest.mark.parametrize("mode", ["preview", "purge"])
@pytest.mark.parametrize("damage", [
    bad_md5, bad_directory, bad_version, truncated, key_past_the_end, body_past_the_end, body_before_the_key_ends,
    empty_key, key_without_its_end, link_to_a_file, link_to_a_directory, fifo, unreadable_file, unreadable_directory,
    unknown_directory, writable_by_others])
def test_any_doubt_removes_nothing(cache, tmp_path, capsys, damage, mode):
    good = put(cache, TIDE[1])
    damage(cache, tmp_path)
    try:
        assert purge.main([mode]) == 3
        out, err = capsys.readouterr()
        assert "nothing was removed" in err and "OK" not in out and good.exists()
    finally:
        for path in cache.rglob("*"):
            if path.is_dir() and not path.is_symlink():
                path.chmod(0o700)


def test_a_cache_that_is_missing_a_link_or_not_ours_stops(cache, tmp_path, monkeypatch):
    good = put(cache, TIDE[1])
    (tmp_path / "link").symlink_to(cache)
    for path in (tmp_path / "none", tmp_path / "link"):
        monkeypatch.setattr(purge, "CACHE", str(path))
        assert purge.main(["purge"]) == 3
    monkeypatch.setattr(purge, "CACHE", str(cache))
    monkeypatch.setattr(purge.os, "geteuid", lambda: os.getuid() + 1)
    assert purge.main(["purge"]) == 3 and good.exists()


def between_scans(monkeypatch, before):
    """before[n] runs just before the n-th scan: 2 removes, 3 checks."""
    real, calls = purge.scan, []

    def scan(root, remove=None):
        calls.append(1)
        before.get(len(calls), lambda: None)()
        return real(root, remove)
    monkeypatch.setattr(purge, "scan", scan)


def test_entries_replaced_expired_or_written_meanwhile(cache, monkeypatch, capsys):
    replaced, expired = put(cache, TIDE[1]), put(cache, TIDE[2])

    def second():
        expired.unlink()
        put(cache, TIDE[1], body=b"newer", written=AFTER)
    between_scans(monkeypatch, {2: second, 3: lambda: put(cache, TIDE[2], written=AFTER)})
    assert purge.main(["purge"]) == 0
    assert "OK purge: removed 1; 1 are new" in capsys.readouterr().out
    assert expired.exists() and not replaced.exists()


def test_an_old_entry_left_behind_is_not_success(cache, monkeypatch, capsys):
    put(cache, TIDE[1])
    between_scans(monkeypatch, {3: lambda: put(cache, TIDE[2])})
    assert purge.main(["purge"]) == 4
    out, err = capsys.readouterr()
    assert "1 entries from before this run" in err and "1 entries were removed" in err and "OK" not in out


@pytest.mark.parametrize("offset, code", [(-1, 4), (0, 0)])
def test_the_limit_between_old_and_new_is_the_start(cache, monkeypatch, offset, code):
    put(cache, TIDE[1])
    between_scans(monkeypatch, {3: lambda: put(cache, TIDE[2], written=STARTED + offset)})
    assert purge.main(["purge"]) == code


def test_an_unconfirmed_key_during_the_purge_is_not_success(cache, monkeypatch, capsys):
    put(cache, TIDE[1])
    between_scans(monkeypatch, {3: lambda: put(cache, OTHER[0], written=AFTER)})
    assert purge.main(["purge"]) == 4
    assert "need confirming" in capsys.readouterr().err


@pytest.mark.parametrize("allowed", [0, 1])
def test_a_failed_removal_says_that_some_may_be_gone(cache, monkeypatch, capsys, allowed):
    for key in TIDE[:3]:
        put(cache, key)
    real, done = os.unlink, []

    def unlink(*args, **kwargs):
        if len(done) == allowed:
            raise PermissionError(13, "denied")
        done.append(1)
        real(*args, **kwargs)
    monkeypatch.setattr(purge.os, "unlink", unlink)
    assert purge.main(["purge"]) == 4 and len(files(cache)) == 3 - allowed
    out, err = capsys.readouterr()
    assert "some entries may have been removed" in err and "find the cause" in err and "OK" not in out


def test_files_nginx_is_writing_are_left_alone(cache):
    path = put(cache, TIDE[1])
    writing = path.with_name(path.name + ".0000000012")
    path.rename(writing)
    assert purge.main(["purge"]) == 0 and writing.exists()


def test_the_response_is_not_read(cache, monkeypatch):
    put(cache, TIDE[2], body=b"x" * 100000)
    real, reads = os.pread, []
    monkeypatch.setattr(purge.os, "pread", lambda fd, n, at: reads.append(at + n) or real(fd, n, at))
    assert purge.main(["preview"]) == 0
    assert max(reads) == 343 + len(TIDE[2])


@pytest.mark.parametrize("args", [[], ["--purge"], ["purge", "x"]])
def test_usage(cache, args):
    good = put(cache, TIDE[1])
    assert purge.main(args) == 2 and good.exists()


def test_it_works_on_the_vm24_cache_only_and_is_not_a_runtime_file():
    assert purge.CACHE == "/tmp/nginx-api-cache"
    assert purge.HOSTS == {b"eco.odb.ntu.edu.tw", b"eco.odb.ntu.edu.tw:443"}
    assert purge.ENDPOINTS == {b"/api/tide", b"/api/tide/forecast"}
    assert "tide_cache_purge" not in (SCRIPT.parent / "replace_runtime_files.sh").read_text()
