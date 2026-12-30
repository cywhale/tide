# Repository Guidelines

## Project Structure & Module Organization
Application code lives in `src/` with runtime store access centralized in
`src/store_adapter.py` and bbox planning/cap enforcement in
`src/query_planner.py`. HTTP entry points are collected in `tide_app.py`,
while deployment scripts and PM2 config sit in `conf/` (`start_app.sh`,
`ecosystem.config.js`). Model assets and Zarr grids belong in `data/`
(never commit large stores). Legacy exploratory notebooks are under `dev/`
and `examples/`; TPXO10 conversion, gate scripts, benchmark evidence, and
visual QA notebooks live under `dev_tpxo10/`. Specs for public contracts
live in `specs/`, and regression fixtures/scripts reside in `test/` and
`tests/`.

## Build, Test, and Development Commands
Use the production/runtime environment from the repo root:
```bash
uv sync
uv run pytest
```
Run the API locally with hot reload when you do not need TLS:
```bash
uvicorn tide_app:app --reload --port 8040
```
`conf/start_app.sh` is the VM24 production launcher: it selects the approved
Gunicorn binary and binds `127.0.0.1:8040`; Tide does not need Dask TLS files.
For a local production-like stack, run Gunicorn directly. Dask is kept in the
`dask-tools` dependency group for local simulation and benchmark tools:
```bash
uv sync --group dask-tools
```
The TPXO10 conversion environment is separate:
```bash
cd dev_tpxo10
uv sync
uv run pytest
```
Do not mix pyTMD generations in one environment: runtime remains on pyTMD
2.2.8, while `dev_tpxo10/` conversion/golden tools use pyTMD 3.x.

## Coding Style & Naming Conventions
Follow PEP 8: 4-space indentation, `snake_case` for functions/variables, and CapWords for Pydantic models. Keep functions vectorized with NumPy/xarray, avoid side effects in `src/` helpers, and prefer explicit type hints on public interfaces (see `tide_app.py`). Use docstrings to describe coordinate assumptions and units (e.g., meters vs. centimeters). Configuration toggles belong in `src/config.py`; avoid scattering constants in handlers.

## Testing Guidelines
Use `tests/` for pytest suites and `test/` for legacy fixtures/notebooks.
Keep synthetic station fixtures in JSON under `test/` and reuse them to
avoid touching production data. When tests depend on large Zarr archives,
gate them with environment checks so CI can skip when datasets are absent.
The v0.3.0 gate record is in `dev_tpxo10/TESTING.md` and
`dev_tpxo10/STAGE3_G3_CLOSEOUT.md`; update those files when adding new
gate evidence. `dev_tpxo10/plot_tide.ipynb` is manual visual QA for tidal
current maps, not a binding gate.

## Commit & Pull Request Guidelines
Recent history favors concise, imperative summaries (`fix truncate mode when scaling heights`). Use the first line ≤72 chars, optionally add context after a colon, and reference issues with `#id` when relevant. PRs must explain the user-facing effect, list new commands or configs, and include screenshots or API responses for UI/API tweaks. Mention data/schema migrations explicitly and confirm `pytest` plus the relevant notebooks (if any) were exercised.

## Security & Configuration Tips
Store TLS keys in `conf/` only for local testing; never check real
certificates, `.env`, API tokens, or VM credentials into Git. The API loads
the tide store at startup through the v0.3.0 store adapter
(`src/store_adapter.py`, D9): the path is resolved by `get_zarr_path()`
(env `TIDE_ZARR_PATH`, default `data/tpxo10.zarr`). `TIDE_ZARR_PATH` is read
only from the process environment (no `.env` loading) and a relative value
resolves against the process cwd, so operators must give an absolute store
path. Rollback to the legacy store keeps the current runtime and only
switches `TIDE_ZARR_PATH` (see `dev_tpxo10/DEPLOYMENT_VM24.md`); the adapter
detects either schema fail-closed.

Runtime code must read the store through the adapter + query planner, never
through hardcoded `xr.open_zarr(...)`. Bbox/map queries must go through
`plan_bbox()` so `MAX_BBOX_CELLS=500_000` (env
`TIDE_MAX_BBOX_CELLS`) is enforced before materialization. TPXO10 invalid
cells (`flag==2`) must propagate as missing/null, never as fabricated zero.
Pass longitudes to the adapter as the user gave them, in [-180, 180] or
[0, 360]: `sel_point`, `sel_points`, and `bbox_indices` treat the store
longitudes as a circle. No node is at 0 or 360 in the TPXO stores (the nearest
is 359.999996), so never clip, wrap, or nudge a longitude in a handler, and
reject bad input with `valid_lonlat()`. Only `bbox_arc()` decides which way
round a bbox goes; call it before anything that uses the width. Pass
`default_tol=True` only for the default tolerance, never for a user's `tol`.
TPXO10 store reads use the direct adapter path (`chunks=None`). The Tide API
does not create a Dask client or submit Dask tasks. Dask remains available in
the separate `dask-tools` dependency group for benchmarks and local
simulation; it is not part of the Tide API runtime dependency set.

Never fetch a URL supplied in a request. `/api/tide/const` parses `jsonsrc`
only as bounded inline JSON (`parse_jsonsrc()` in `tide_app.py`);
`tests/test_const_jsonsrc.py` checks that no request reaches the network.

The shared Dask scheduler and worker on VM24 were retired on 2026-12-28.
Neither Tide nor MHW uses a Dask client any more, and no Tide deployment
depends on Dask. `src/dask_client_manager.py` remains as a no-op compatibility
shim. Never commit Dask or HTTPS credentials.

## Production Notes
VM24 production serves TPXO10 from the non-git release directory
`~/python/tide_tpxo10_atlas_v2`, not from the legacy `~/python/tide`
checkout. The legacy checkout still holds the TPXO9 store used for rollback,
but its old code is not TLS-compliant and is not a standard rollback path.
Operator details, rollback commands, and their verification status live in
`dev_tpxo10/DEPLOYMENT_VM24.md`; the VM24 runbook
`/home/odbadmin/python/conf/DASK_TLS_RUNBOOK.md` is kept as history and for a
possible later restoration of Dask.

The production runtime is v0.3.6 / API v1.1.0, deployed on 2026-12-30 from
`8b8b401` (PR #20: exact query times). Its recovery target is v0.3.5
(`4ec98e0`), deployed on 2026-12-29. Never go below v0.3.4: v0.3.3 (deployed on
2026-11-09) and earlier fetch remote URLs from `jsonsrc`.

Deploy and recover only with `conf/tide_stop_first.sh deploy|recover`, run from
the merged checkout of that release as in the v0.3.6 section of
`dev_tpxo10/DEPLOYMENT_VM24.md`, after the canary passed. It stops `tide` and
no other app, replaces the files, and starts it, because a running `--reload`
worker can mix old and new modules. It checks everything it relies on before
the stop; if it refuses, nothing has changed. The scripts it uses are not
deployment steps of their own:

- `conf/replace_runtime_files.sh` backs up, replaces, and restores the files
  in its `MANIFEST`, six since v0.3.6. Never run it while `tide` runs. A
  changed runtime module must be in `MANIFEST`; it cannot add a file the
  release does not have.
- `conf/pm2_app_lifecycle.sh` does the PM2 stop and the stopped -> start.
- `conf/pm2_restart_check.sh` is not part of such a deployment. Earlier
  rollouts used it; their sections in the runbook are history.

A deployment is complete only when the script printed `OK stop-first deploy`,
the HTTPS smoke and `checks time 443` chained after it passed, the owner has
purged Tide's nginx cache, `checks cache` passed, and no other service changed.
Dask is not part of it: do not start, stop, or check Dask for a Tide
deployment. The table in the runbook's "v0.3.6 recovery" decides about a failure:

- certainly before the stop: stop, no `recover`;
- no `NEXT` line and not certain how far the script got (killed, output lost):
  the state is unknown and `tide` may be stopped. Do not assume that the old
  version still runs. Only read PM2, runtime hashes, backups, and log; no
  `recover`; report to the owner;
- after the stop, in the script, the HTTPS smoke, or `checks time 443`: run
  `recover` with the same `WORK`, if the PM2 daemon is healthy;
- only in the purge or `checks cache`: report; do not switch versions over it;
- once the deployment is over: `recover` only with a new authorization by the
  owner, after "Going back later" in that section. That a runbook describes a
  recovery is never an authorization to run it.

If `recover` refuses or fails, the state of the backups is unknown, or the PM2
daemon is missing or unhealthy, stop and report to the owner: run no `pm2` command (a `pm2` CLI that cannot reach a
daemon starts one) and write no release file. `pm2_restart_check.sh
--daemon-only` and `ps` are safe for a read-only look. `recover` was rehearsed
on VM24 with the real PM2 5.4.2 and dummy apps; it has never run in production.

Through `service.oc.ntu.edu.tw`, the frontend proxy of the Hidy viewer, check
only `/api/tide` (a fixed time, a time range, and the current time): Hidy uses
nothing else. Check the forecast, const, and OpenAPI directly on 443.

The public frontend caches replies, up to 10 days for a fixed URL. A release
that changes what a URL returns must therefore end with a purge of Tide's
entries (`conf/tide_cache_purge.py`, run by the owner), and so must its
recovery. Entries that nginx could no longer replace, because the new reply
says `no-store`, never go away by themselves. A handler whose reply depends on
the current time or on incomplete data must send `NO_STORE`
(`src/tide_forecast.py`); decide that from the parsed query
(`parse_query_time()` in `src/model_utils.py`), not from the URL.

Tests: `tests/test_tide_stop_first.py` (the whole sequence and its failures,
with dummy apps), `tests/test_v035_runbook.py` and
`tests/test_v036_runbook.py` (the runbook's commands and
`conf/tide_rollout_checks.py`, its HTTP checks),
`tests/test_tide_cache_purge.py` (the purge, on made-up cache files),
`tests/test_stop_first_scripts.py`, and `tests/test_ops_scripts.py`.

Never `pip install` into the shared VM24 py311 by hand. It also serves MHW,
and Tide and MHW run with `--reload`, so they reload as soon as package files
change. The owner-authorized Zarr
2.18.7 alignment was applied to the shared VM24 py311 on 2026-11-03 through
`conf/py311_zarr_align.sh`. The validated stop-first order stopped MHW, Tide,
the Dask worker, and the Dask scheduler with
`conf/pm2_app_lifecycle.sh`, required no process to use py311
(`conf/py311_quiescent.sh`, run as root, fails closed on any live process it
cannot inspect), applied Zarr, verified the result with
`conf/py311_zarr_state.sh`, and started the services with their checks.
Services never started against `STATE unknown`. Start a stopped PM2 app with `pm2 restart`
(as the lifecycle script does), never `pm2 start NAME`, which can create a
new app. This 2026-11-03 maintenance is complete; do not repeat it without a
new owner-approved change. Do not assume the MHW cron uses py311.

For deployment scripts, do not assume an interactive shell PATH.
`conf/start_app.sh` runs only an explicitly set absolute `GUNICORN_BIN` or
the VM24 py311 Gunicorn, and exits with an error otherwise. There is no
`uv run` or PATH fallback, so a PM2 start can never create or sync a uv
environment; `tests/test_start_app_launcher.py` enforces this. Public API
users cannot select TPXO9; TPXO9 is deprecated and retained only for
operator rollback.

Never run a test or canary instance through PM2 on VM24: the `tide` entry is
the production app, and its `pre_stop` would kill every process whose command
line contains `tide_app` (PM2 5.4.2 never runs `pre_stop`; do not rely on it
either way). Start
a canary from a separate checkout or worktree, never by writing new code
into the release directory (production runs with `--reload`, so any edit
there reloads the live workers). Run it with the py311 Gunicorn on
`127.0.0.1:8041`, without PM2, `conf/start_app.sh`, or `--reload`, with an
absolute `TIDE_ZARR_PATH`, and stop it by PID. Smoke HTTPS against the
certificate's hostname with `conf/https_smoke.sh` (`curl --resolve`,
`--fail-with-body`, HTTP 200 required); never disable verification with
`curl -k`. Compare against production through the public HTTPS frontend
with an explicit `--prod-port 443`. The internal Gunicorn listener on 8040
still serves an expired certificate, so verified requests to it fail. Use
a valid certificate for the canary itself, not the release directory's
`conf/*.pem`. Dask scheduler TLS checks apply to the shared cluster and its
clients, not Tide API startup after the client-removal change. PM2 dummy
configs under `/home/odbadmin/tmp` must be `.cjs`,
because that tree is in ES module scope. Report Dask transport evidence
(scheduler client registration, a trivial task with the same credentials)
separately from the Tide API/store smoke only when testing the shared Dask
service itself; the deployed Tide API no longer has a Dask client.
PM2 environment tests must use a
separate `PM2_HOME` on every `pm2` command, with a dummy app that has no
`pre_stop` and is not a `tide_app` process; never use the production
`conf/ecosystem.config.js` for them. The full procedures are in
`dev_tpxo10/DEPLOYMENT_VM24.md`.
