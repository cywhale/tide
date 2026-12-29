#!/usr/bin/env python3
"""Remove Tide's time series, map, and forecast replies from VM24's nginx
cache, and nothing else: /api/tide/const stays.

    tide_cache_purge.py preview | purge

Run it as the user that owns the cache (nginx), not as root, from a root-owned
copy whose hash was checked: see the v0.3.6 section of
dev_tpxo10/DEPLOYMENT_VM24.md. Only counts are printed, never a query.

An entry is selected if the key in nginx's own file header has this host and
one of the two endpoints, and the MD5 of that key is the file's name. Only the
fixed header and the key after it are read, not the response. A Tide key with
another host or spelling needs a person to look at it: it stops both modes.

Exit: 0 preview passed, or purge done; 2 usage; 3 stopped, nothing was removed;
4 stopped after the removal began: find the cause before anything else.
"""
import errno
import hashlib
import os
import posixpath
import re
import stat
import struct
import sys
import time
from collections import Counter
from urllib.parse import unquote_to_bytes

CACHE = "/tmp/nginx-api-cache"      # levels=1:2
HOSTS = {b"eco.odb.ntu.edu.tw", b"eco.odb.ntu.edu.tw:443"}
ENDPOINTS = {b"/api/tide", b"/api/tide/forecast"}
OTHER = "other"

# ngx_http_file_cache_header_t of a 64-bit nginx: the version is at 0, and
# header_start (after the key) and body_start at 54. "\nKEY: " follows it.
VERSION = 5
HEADER = struct.Struct("=Q46xHH")
KEY_MARK = b"\nKEY: "
KEY_AT = 336 + len(KEY_MARK)
NAME = re.compile(r"[0-9a-f]{32}")


class Stop(Exception):
    pass


def open_dir(name, parent=None):
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


def read_key(name, parent):
    """(key, mtime_ns) of one cache file."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Stop(f"{name} is not a regular file")
        head = os.pread(fd, KEY_AT, 0)
        if len(head) < KEY_AT:
            raise Stop(f"{name} is shorter than an nginx cache header")
        version, key_end, body_start = HEADER.unpack_from(head)
        if version != VERSION or head[-len(KEY_MARK):] != KEY_MARK:
            raise Stop(f"{name} is not in nginx cache format {VERSION}")
        if not KEY_AT < key_end <= body_start <= info.st_size:
            raise Stop(f"{name} has impossible lengths in its header")
        key = os.pread(fd, key_end - KEY_AT, KEY_AT)
    finally:
        os.close(fd)
    if len(key) != key_end - KEY_AT or key[-1:] != b"\n":
        raise Stop(f"{name} has no complete key")
    return key[:-1], info.st_mtime_ns


def endpoint(key):
    """The endpoint to purge, OTHER for a Tide key of another host or spelling,
    or None for anything else."""
    host, slash, rest = key.partition(b"/")
    path = (slash + rest).partition(b"?")[0]
    if path in ENDPOINTS and host.lower() in HOSTS:
        return path.decode()
    if posixpath.normpath(re.sub(rb"/+", b"/", unquote_to_bytes(path))) in ENDPOINTS:
        return OTHER
    return None


def walk(root):
    """(directory fd, first level, second level, name) of each entry."""
    for one in sorted(os.listdir(root)):
        if not re.fullmatch(r"[0-9a-f]", one):
            raise Stop(f"unexpected entry {one!r} in the cache directory")
        first = open_dir(one, root)
        try:
            for two in sorted(os.listdir(first)):
                if not re.fullmatch(r"[0-9a-f]{2}", two):
                    raise Stop(f"unexpected entry {two!r} in {one}")
                second = open_dir(two, first)
                try:
                    for name in os.listdir(second):
                        if NAME.fullmatch(name):    # else a file nginx is still writing
                            yield second, one, two, name
                finally:
                    os.close(second)
        finally:
            os.close(first)


def scan(root, remove=None):
    """({name: mtime_ns} of the entries to purge, counts). With `remove`, only
    those names are read: each is verified again and removed."""
    found, counts = {}, Counter()
    for parent, one, two, name in walk(root):
        if remove is not None and name not in remove:
            continue
        try:
            key, mtime = read_key(name, parent)
            counts["entries"] += 1
            kind = endpoint(key)
            if kind is None:
                continue
            if hashlib.md5(key).hexdigest() != name or name[-1] != one or name[-3:-1] != two:
                raise Stop(f"{name} holds a Tide key that is not its own")
            counts[kind] += 1
            if kind == OTHER:
                continue
            if remove is not None:
                os.unlink(name, dir_fd=parent)
            found[name] = mtime
        except OSError as exc:
            if exc.errno != errno.ENOENT:           # nginx expires entries itself
                raise
    return found, counts


def show(title, counts):
    print(title)
    for kind in sorted(e.decode() for e in ENDPOINTS):
        print(f"  {counts[kind]:7d}  {kind}")
    print(f"  {counts[OTHER]:7d}  Tide entries under another host or spelling")
    print(f"  {counts['entries']:7d}  entries read, all services")


def check_other(counts):
    if counts[OTHER]:
        raise Stop(f"{counts[OTHER]} Tide entries under another host or spelling need confirming")


def main(args):
    if args not in (["preview"], ["purge"]):
        print(__doc__, file=sys.stderr)
        return 2
    code, state = 3, "nothing was removed"
    started = int(time.time() * 1e9)
    try:
        root = open_dir(CACHE)
        info = os.fstat(root)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o022:
            raise Stop(f"{CACHE} must belong to the user running this, and only that user may write it")
        found, counts = scan(root)
        show("found:", counts)
        check_other(counts)
        if args == ["preview"]:
            print(f"OK preview: purge would remove {len(found)}; nothing was removed")
            return 0

        code, state = 4, "some entries may have been removed: find the cause before running purge again"
        removed, _ = scan(root, remove=found)
        state = f"{len(removed)} entries were removed, but the check after it failed: find the cause"
        left, counts = scan(root)
        show("after:", counts)
        old = sum(mtime < started for mtime in left.values())   # later ones are new replies
        if old:
            raise Stop(f"{old} entries from before this run are still there")
        check_other(counts)
        print(f"OK purge: removed {len(removed)}; {len(left)} are new since it started")
        return 0
    except (Stop, OSError) as exc:
        print(f"FAIL: {exc}; {state}", file=sys.stderr)
        return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
