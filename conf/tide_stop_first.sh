#!/bin/bash
# Deploy a Tide release with the service stopped, or go back to the version it
# replaced. Only the PM2 app `tide` is stopped or started.
#
#   tide_stop_first.sh deploy  --src CHECKOUT --commit NEW --base OLD --work NEW_DIR
#   tide_stop_first.sh recover --src CHECKOUT --commit NEW --base OLD --work DIR
#       [--rel DIR] [--port 8040] [--canary-port 8041] [--pm2 PATH]
#       [--pm2-home DIR] [--gunicorn PATH] [--timeout 60] [--settle 10]
#
# SRC is a clean checkout at NEW that also contains OLD, the version in
# production. Both are full commit hashes. Every comparison is of file contents
# with the commit, for all runtime files (tide_app.py, __init__.py, src/*.py,
# conf/start_app.sh, conf/ecosystem.config.js).
#
# deploy:  before the stop, the release is exactly OLD, NEW changes only files
#   that replace_runtime_files.sh replaces, tide is online, no other process
#   mentions tide_app (a canary, for example), and the canary port is free.
#   Then: stop tide; no tide_app process is left and the port is free; replace
#   the files; the release is exactly NEW; start tide; two workers run and the
#   port accepts connections.
# recover: for a deploy that failed, or a NEW that starts but fails its checks.
#   The state is decided before anything changes. If the release is exactly OLD
#   it is only started (or left alone if online). If every replaced file is OLD
#   or NEW, the rest is OLD, and the backups in WORK match their record and are
#   OLD, tide is stopped, the backups are restored, and OLD is started. Anything
#   else, or a PM2 daemon that is not healthy, changes nothing: report it to the
#   owner.
# Both stop tide only when no other process mentions tide_app.
#
# Files are never written while tide runs. Any failure exits non-zero and says
# what to do next.
set -euo pipefail
shopt -s inherit_errexit 2>/dev/null || true

die() { echo "FAIL: $*" >&2; exit 1; }
usage() { sed -n '2,31p' "$0" >&2; exit 2; }

[ $# -ge 1 ] || usage
MODE=$1
shift
REL=/home/odbadmin/python/tide_tpxo10_atlas_v2
# v0.3.4, the first version that fetches no URL from jsonsrc: never go below it.
SSRF_FIX=680ec33942928dc383dba2a05c2b5866dd323e66
SRC="" COMMIT="" BASE="" WORK="" PORT=8040 CANARY_PORT=8041
PM2=$HOME/.npm-global/bin/pm2
PM2_DIR=/home/odbadmin/.pm2
GUNICORN=/home/odbadmin/.pyenv/versions/py311/bin/gunicorn
TIMEOUT=60 SETTLE=10
while [ $# -gt 0 ]; do
  case "$1" in
    --rel) REL=${2:?--rel needs a value}; shift 2 ;;
    --src) SRC=${2:?--src needs a value}; shift 2 ;;
    --commit) COMMIT=${2:?--commit needs a value}; shift 2 ;;
    --base) BASE=${2:?--base needs a value}; shift 2 ;;
    --work) WORK=${2:?--work needs a value}; shift 2 ;;
    --port) PORT=${2:?--port needs a value}; shift 2 ;;
    --canary-port) CANARY_PORT=${2:?--canary-port needs a value}; shift 2 ;;
    --pm2) PM2=${2:?--pm2 needs a value}; shift 2 ;;
    --pm2-home) PM2_DIR=${2:?--pm2-home needs a value}; shift 2 ;;
    --gunicorn) GUNICORN=${2:?--gunicorn needs a value}; shift 2 ;;
    --timeout) TIMEOUT=${2:?--timeout needs a value}; shift 2 ;;
    --settle) SETTLE=${2:?--settle needs a value}; shift 2 ;;
    *) usage ;;
  esac
done
case "$MODE" in deploy|recover) ;; *) usage ;; esac
[ -n "$SRC" ] && [ -n "$WORK" ] || usage
for c in "$COMMIT" "$BASE"; do
  [[ $c =~ ^[0-9a-f]{40}$ ]] || die "--commit and --base need full commit hashes, got '$c'"
done

REPLACE=$SRC/conf/replace_runtime_files.sh
life() {   # life MODE: act on tide only, with every check of that helper
  local mode=$1
  local args=(--pm2 "$PM2" --pm2-home "$PM2_DIR" --name tide --timeout "$TIMEOUT" --settle "$SETTLE")
  case "$mode" in stop|start) args+=(--match "$APP" --expect-exec "$GUNICORN") ;; esac
  "$SRC/conf/pm2_app_lifecycle.sh" "$mode" "${args[@]}"
}

# --- file states ---------------------------------------------------------
runtime_files() {   # paths at COMMIT $1
  local all
  all=$(git -C "$SRC" ls-tree --name-only "$1" -- tide_app.py __init__.py src/ \
          conf/start_app.sh conf/ecosystem.config.js) || return 1
  grep -E '^(tide_app\.py|__init__\.py|src/[^/]*\.py|conf/.*)$' <<< "$all"
}
# same COMMIT ROOT FILE. pipefail: a git or cmp failure is "not the same".
same() { git -C "$SRC" show "$1:$3" 2>/dev/null | cmp -s - "$2/$3"; }
release_is() {   # every runtime file is the one of COMMIT $1
  local f
  for f in $FILES; do
    same "$1" "$REL" "$f" || { echo "$f is not that of $1" >&2; return 1; }
  done
}
in_manifest() { grep -qxF -- "$1" <<< "$MANIFEST"; }
known_mixture() {   # replaced files are BASE or COMMIT, all others BASE
  local f
  for f in $FILES; do
    same "$BASE" "$REL" "$f" && continue
    in_manifest "$f" && same "$COMMIT" "$REL" "$f" && continue
    echo "$f is of neither $BASE nor $COMMIT" >&2
    return 1
  done
}
backup_is_base() {   # the record is complete, the copies match it and BASE
  local f
  "$REPLACE" verify-backup --work "$WORK" >&2 || return 1
  for f in $MANIFEST; do
    same "$BASE" "$WORK/backup" "$f" \
      || { echo "$WORK/backup/$f is missing or not that of $BASE" >&2; return 1; }
  done
}

# --- processes -----------------------------------------------------------
APP=tide_app:app
# strays WORD PID [mine]: processes that mention WORD, other than PID (0: none)
# and its children and, with "mine", other than this script and its ancestors.
# Fails if ps, awk, or grep does, or if the table lacks this script or PID.
strays() {
  local table others
  table=$(ps -eo pid=,ppid=,args=) || return 1
  others=$(awk -v p="$2" -v me="$$" -v skip="${3:-}" '
    { parent[$1] = $2; line[NR] = $0; pid[NR] = $1 }
    END {
      if (!(me in parent) || (p > 0 && !(p in parent))) exit 1
      while (skip && me in parent && !(me in mine)) { mine[me]; me = parent[me] }
      for (i = 1; i <= NR; i++)
        if (!(p > 0 && (pid[i] == p || parent[pid[i]] == p)) && !(pid[i] in mine)) print line[i]
    }' <<< "$table") || return 1
  grep -w -- "$1" <<< "$others" || [ $? = 1 ]
}
no_strays() {
  local found
  found=$(strays "$@") || die "cannot read the process table"
  [ -z "$found" ] || die "other $1 processes run: $found"
}
port_is_free() {   # a listener, or any other error, makes the bind fail
  python3 -I -c '
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1])))
' "$1" 2>/dev/null
}
port_answers() {
  python3 -I -c '
import socket, sys
socket.create_connection(("127.0.0.1", int(sys.argv[1])), 3).close()
' "$1" 2>/dev/null
}
check_stopped() {
  local s
  s=$(life status) || die "cannot read the PM2 state of tide"
  [[ $s == "stopped 0 "* ]] || die "tide is not stopped: $s"
  no_strays "$APP" 0 mine
  port_is_free "$PORT" || die "port $PORT is still in use"
}
# stop_tide PID NEXT: the only place that stops tide. Its PM2 entry has a
# pre_stop that kills whatever mentions the word tide_app. PM2 5.4.2 never runs
# it, but do not rely on that: refuse while anything but tide itself mentions
# the word, the shells that called this script included. Once tide is stopped
# only the app itself (tide_app:app) counts, so that an open editor cannot keep
# tide down.
stop_tide() {
  NEXT="NEXT: tide was not stopped and nothing was changed. When no other process mentions tide_app (the calling shell included), run this again."
  no_strays tide_app "$1"
  NEXT=$2
  life stop
  check_stopped
}
start_and_check() {
  local pid table workers waited=0
  life start || die "tide did not start"
  until port_answers "$PORT"; do
    [ "$waited" -lt "$TIMEOUT" ] || die "nothing listens on port $PORT after ${TIMEOUT}s"
    sleep 1
    waited=$((waited + 1))
  done
  pid=$(life pid) || die "tide is not online"
  table=$(ps -eo pid=,ppid=,args=) || die "cannot read the process table"
  workers=$(awk -v p="$pid" '$2 == p' <<< "$table" | grep -cw -- "$APP" || true)
  [ "$workers" = 2 ] || die "tide has $workers workers, expected 2"
  no_strays "$APP" "$pid" mine
}

# --- checks common to both modes; nothing changes here -------------------
head=$(git -C "$SRC" rev-parse HEAD) || die "$SRC is not a checkout"
[ "$head" = "$COMMIT" ] || die "$SRC is at $head, not $COMMIT"
changes=$(git -C "$SRC" status --porcelain) || die "git status failed in $SRC"
[ -z "$changes" ] || die "$SRC is not clean: $changes"
git -C "$SRC" merge-base --is-ancestor "$SSRF_FIX" "$BASE" \
  || die "$BASE does not contain the jsonsrc fix ($SSRF_FIX)"
git -C "$SRC" merge-base --is-ancestor "$BASE" "$COMMIT" || die "$COMMIT is not based on $BASE"
MANIFEST=$("$REPLACE" manifest) && [ -n "$MANIFEST" ] || die "cannot read the manifest"
FILES=$(runtime_files "$COMMIT") && base_files=$(runtime_files "$BASE") || die "cannot list the runtime files"
[ "$FILES" = "$base_files" ] || die "$COMMIT adds or removes runtime files"
state=$(life status) || die "PM2 is not healthy or tide is in transition; change nothing and report to the owner"

NEXT=""
trap '[ $? = 0 ] || [ -z "$NEXT" ] || echo "$NEXT" >&2' EXIT

if [ "$MODE" = deploy ]; then
  [ ! -e "$WORK" ] || die "work directory already exists: $WORK"
  release_is "$BASE" || die "the release is not $BASE; nothing was changed"
  changed=$(git -C "$SRC" diff --name-only "$BASE" "$COMMIT" -- $FILES) || die "cannot compare $BASE and $COMMIT"
  for f in $changed; do
    in_manifest "$f" || die "$f changes but $REPLACE does not replace it"
  done
  pid=$(life pid) || die "tide is not online"
  port_is_free "$CANARY_PORT" || die "port $CANARY_PORT is in use: stop the canary first"

  stop_tide "$pid" "NEXT: tide may be stopped. Run '$0 recover' with the same options; do not restore or start by hand."
  release_is "$BASE" || die "the release changed while tide was stopping"
  "$REPLACE" deploy --rel "$REL" --src "$SRC" --commit "$COMMIT" --work "$WORK"
  release_is "$COMMIT" || die "the release is not exactly $COMMIT"
  start_and_check
  echo "OK stop-first deploy: tide runs $COMMIT; backups of $BASE in $WORK/backup"
  exit 0
fi

NEXT="NEXT: stop here and report to the owner; run no pm2 command and write no file."
restore=no
if ! release_is "$BASE" 2>/dev/null; then
  known_mixture || die "unknown runtime file; nothing was changed"
  backup_is_base || die "the backups are not verified as $BASE; nothing was changed"
  restore=yes
elif [[ $state == online\ * ]]; then
  echo "OK recover: the release is $BASE and tide is online; nothing to do"
  exit 0
fi
if [[ $state == stopped\ * ]]; then
  check_stopped
else
  read -r _ pid _ <<< "$state"
  stop_tide "$pid" "$NEXT"
fi
if [ "$restore" = yes ]; then
  "$REPLACE" restore --rel "$REL" --work "$WORK"
fi
release_is "$BASE" || die "the release is not exactly $BASE; tide stays stopped"
start_and_check
echo "OK recover: tide runs $BASE"
