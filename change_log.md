#### ver 0.3.6 / API v1.1.0 (production deployed 2026-12-30) Compute tides at the requested UTC time

    -- `/api/tide` predicts for the time asked. Before, minutes, seconds, and offsets were only copied to the output: 06:10 and 14:00+08:00 had the values of 06:00 and 14:00 UTC. Queries at whole UTC hours return the same values as v0.3.5.
    -- An omitted `start` is the current UTC time; before, it was the server's local time labeled as UTC. A time of day alone is on the current UTC date. `start` and `end` use the same current time.
    -- `start` and `end` with different offsets are compared as UTC, put in order, and then limited to 30 days (721 values); output times have the offset of the earlier one. Before, some of these returned HTTP 500, or more than 30 days if `end` was before `start`.
    -- `/api/tide/forecast`: events in zones that are not whole hours (+05:30, +05:45, -03:30) were off by the minutes of the zone. Other zones are unchanged.
    -- Now HTTP 400: offsets with 60 or more minutes or 24 or more hours (+08:60 was read as +09:00); zone names other than UTC, GMT, and Z, also with an offset (`CST`, `EST`, `UTC+8`, `GMT+0800`); more than one offset in a time; times outside 1677-2262 in every notation (some returned HTTP 500); a forecast `tz` outside -12:00 to +14:00 (before, moved to -12:00 or +14:00); a forecast `tz` without its colon (+0800, 0010), which was read as hours, or in another notation than ±HH:MM and decimal hours (1e1); forecast dates 0001-01-01 and 9999-12-31. In JavaScript, use `Date.toISOString()`, not `Date.toString()`.
    -- A `+` that arrives as a space (`2026-12-29T14:10:00 08:00`) is accepted as an offset in this one form. Send `%2B`.
    -- Replies that depend on the current time have `Cache-Control: no-store` and `X-Accel-Expires: 0`, so that a proxy does not serve an old "now". The same holds for a forecast without a date or with missing sun/moon data. Queries for fixed times stay cacheable.
    -- A malformed or partial USNO reply no longer fails the forecast: tide events and the valid sun/moon data are returned, `meta.status` has a fixed text, and nothing incomplete is kept in memory.
    -- Known limits, unchanged: the time conversion is a day off in some months before 1901-02 and after 2100-02, and a forecast can miss an event within about half an hour of local midnight.
    -- Operators: `conf/replace_runtime_files.sh` now also replaces `src/model_utils.py` (six files). After a deployment or a recovery, remove Tide's entries from the nginx cache with `conf/tide_cache_purge.py`; they do not expire by themselves.

#### ver 0.3.5 / API v1.1.0 (production deployed 2026-12-29) Fix longitude selection around 0 degrees and above 180

    -- Every point query now selects the nearest model grid cell around the circle, in one place (`src/store_adapter.py`). Before, `/api/tide/const` rejected a whole request containing lon=0, `/api/tide` and `/api/tide/forecast` used the cell at 0.033 for lon=0 to 0.0167, and `/api/tide` and `/api/tide/const` silently returned the values at 180 for longitudes above 180. The forecast rejected those.
    -- Longitudes may be given in [-180, 180] or [0, 360] on all endpoints, including the forecast. Out-of-range or non-finite coordinates return HTTP 400; before, `/api/tide` and `/api/tide/const` moved them to the nearest limit.
    -- `/api/tide/const` returns `longitude` exactly as given; 0 < lon < 0.017 used to come back as 0.017.
    -- Bbox queries include the grid column next to 0 when they start there, accept 0-360 longitudes, and return the full circle for -180..180 (before: one column), subject to the unchanged area and cell limits. With `sample` > 1, a bbox starting at 0 to 0.0167 therefore starts one column further west.
    -- A reversed bbox (lon0 > lon1) is the shorter way between its ends: 170 to -170 is 20 degrees across 180 and 350 to 10 is 20 degrees across 0. Before, the ends were always sorted, so 170 to -170 was 340 degrees; now only up to 180 degrees apart. lon0 < lon1 is still used as given, however wide. A reversed full circle (360 to 0, 180 to -180) and one longitude below 0 with the other above 180 return HTTP 400.
    -- A positive `tol` stays a strict limit. Only the default half cell covers the grid cell at 0, which is 4e-6 degree wider than the others.
    -- Requests outside these cases return the same values as v0.3.4.
    -- Operators: deploy and recover with `conf/tide_stop_first.sh`, which stops `tide` while it replaces the files. `conf/replace_runtime_files.sh` now also replaces `src/store_adapter.py` and `src/tide_forecast.py`.

#### ver 0.3.4 / API v1.1.0 (production deployed 2026-12-28) Remove remote URL input from /api/tide/const jsonsrc

    -- Security: `/api/tide/const` no longer fetches remote URLs supplied through `jsonsrc`. Download the JSON yourself and pass its content inline, or use lon/lat.
    -- `jsonsrc` accepts an inline JSON object with equal-length `longitude` and `latitude` arrays of finite numbers: at most 256 points and 8192 bytes after URL decoding. Other keys are ignored.
    -- Invalid `jsonsrc`, including a repeated parameter or a repeated coordinate key, returns a fixed HTTP 400 and never falls back to lon/lat. lon/lat queries are unchanged.

#### ver 0.3.3 / API v1.1.0 (production deployed 2026-11-09) Remove Tide's unused Dask client

    -- Tide no longer creates a client connection to the shared Dask scheduler; `conf/start_app.sh` no longer requires or forwards Tide Dask TLS credentials. The shared scheduler, worker, MHW client, and their TLS configuration are unchanged.
    -- Dask is removed from Tide's runtime requirements and retained in the `dask-tools` dependency group for local simulation and benchmark tooling.

#### ver 0.0.1 create tpxo9.zarr

#### ver 0.0.2 u,v = U/(D/100) from transport (API not yet)/n1

#### ver 0.0.3 u,v = small U/(D/100) problem: use pyTMD extract constant (not yet)/n2

#### ver 0.0.4 small U/(D/100) problem: use shallowLimit or without (not yet)/n3

#### ver 0.0.5 re-fill NA in extract_ATLAS_pytmd both extract_constants and interpolate methods (not yet)/n4

#### ver 0.0.6 first draft-version of tide API, re-fill NA by 3*1 neighbors (not yet)/n5

    -- add /tide, /tide/const to load each harmonic constituent
    -- refine project structure before rerun zarr dataset https://github.com/tsutterley/pyTMD/discussions/241

#### ver 0.0.7 Rescale u,v amplitude by model.scale=1e-4 according to pyTMD/pull/243, fill NA/n7

    -- small fix TypeError: expected unicode string, found 15 problem in constituents, fill NA/n11

#### ver 0.0.8 Add nearest method to locate points by Zarr; Validate api results with Jen's paper

    -- change to use pipenv for package version management

#### ver 0.0.9 Use vectorized/nearest method to solve mult-point constituents/fix datetime, mode None problems

    -- change wide dataframe format is default. Specify mode=long if long format is preferred
    -- /tide/const example to plot tidal ellipses. Parallel re-fill-NA savings
    -- fix Parallel re-fill-NA savings deadlock problem by Dask version
    -- add FastAPI pydantic response_model
    -- fix bounding box convert to (0,360) bug
    -- fill 2x2 neighbor NA. Note that trouble to mix tpxo9.zarr/_fillna.zarr should be avoided
    -- small package upgrade/fill_NA trials(15th --> 18th)

#### ver 0.1.0 Add API Readme.md, disclaimer, fastapi lifespan for package upgrade

    -- various package upgrade/test(18->25th), dev files small update

#### ver 0.1.1 Let constituents oscillation contribute 0 not mask as NA

    -- small update in dev files for testing/README.md move swagger doc to Ocean APIverse
    -- various package upgrade/n2/test(->35th), dev files small update

#### ver 0.1.2 Start validation with observation(CWA)/model(Marea API) data

    -- Add validation with NOAA tide observation data api.tidesandcurrents.noaa.gov/
    -- Modify testbench (for CWA, NOAA) bugs e.g. local time (NOAA) to UTC
    -- small update testbench, tpxo9.zarr(->36th), dev files

#### ver 0.2.0 Fix get_tide_series u,v unit conversion bug, upgrade pyTMD 2.1.4 breaking change

    -- a temporary solution to make xarry internal index error when lon=0 but actually at -4.06e-6 (floating error)

#### ver 0.2.1 Fix shared dask worker leak by unique naming scheme for Dask tasks/major package upgrade (numpy v2)
#### ver 0.2.2 Compare Tide API with CMEMS cmems_mod_glo_phy_anfc_merged-uv_PT1H-i

    -- pacakge upgrade/testing files update (->47th)
    -- refine the plots that compare Tide API with CMEMS

#### ver 0.2.3 Fix /api/tide/const one-point not consistent with multi-pts/defaultly use nearest method

    -- fix /api/tide one-point use nearest method error/add error handling when given consitituents but too less

#### ver 0.2.4 End of filling NA of tpxo9.zarr
#### ver 0.2.5 Add a 'truncate' mode: lon/lat/tide to 5/5/3 decimal places. Fix tide-height unit in cm in 'map'. 

    -- fix introduced bug due to previous modification: tide height at time_series has wrong unit scaling and without truncate mode

#### ver 0.2.6 Improve Swagger doc (fix numcodecs==0.15.1 issue zarr-developers/numcodecs/issues/721)

#### ver 0.2.7 Add `/api/tide/forecast` daily summary endpoint and contributor guide

    -- Extracted forecast logic into `src/tide_forecast.py`, calling TPXO9 series + USNO oneday data with caching/robust TZ parsing
    -- Standardized tide timestamps to second precision and surfaced external API failures via `meta.status`
    -- Added AGENTS.md contributor guide and documented the new route wiring in FastAPI; requirements.txt already refreshed for package upgrades

#### ver 0.2.8 Decouple shared Dask service and add reconnect-capable client

#### ver 0.3.0 (G3 gates green; pre-deployment) TPXO9-atlas-v5 -> TPXO10-atlas-v2 data-source migration

    -- New canonical store data/tpxo10.zarr (TPXO10-atlas-v2) on the native Arakawa C-grid: z_Re/z_Im on z-nodes, conversion-time D12 centering produces runtime-facing uz/vz on the z-grid; flag layers (0=source bit-exact / 1=derived inpaint or one-sided / 2=invalid); see specs/v0.3.0_tpxo10_migration_plan.md
    -- API-behavior change (coastline reclassification): TPXO10 redefines the coastline at all C-grid nodes, so some cells that TPXO9 served (via fillna extrapolation) are land in TPXO10 and now return no value. This is a deliberate honesty improvement; ~6.5k z / 66k u / 168k v legacy-valid cells reclassified, all machine-classified at G2 (coastline-reclassification or frozen-rule isolated-no-data, 0 unexplained).
    -- Conversion pipeline rewritten as a single deterministic streaming converter (dev_tpxo10/), retiring the dev/extract_parallel.py + dev/zarr_fillna_*.py flow; project tooling moved to uv; runtime stays on pyTMD 2.2.8 (the Zarr store is the version boundary).
    -- Gates G0->G3 all green (see dev_tpxo10/TESTING.md + STAGE3_G3_CLOSEOUT.md): lossless+deterministic conversion, zero prediction drift (T-D2 0.001mm), tpxo10 faster warm+cold, NOAA observation gate PASS, rollback via TIDE_ZARR_PATH. Deployment (store transfer + service switch) is a separate Codex-owned step; data/tpxo10.zarr is gitignored.

#### ver 0.3.1 / API v1.1.0 Post-deployment TPXO10 cutover and public docs refresh

    -- VM24 production cutover completed: Tide API now serves TPXO10-atlas-v2 by default from a release directory; rollback drill to TPXO9-atlas-v5 verified.
    -- Public API documentation updated for TPXO10 default, API v1.1.0, correct z/u/v units, bbox cell cap, Swagger examples, and `/api/tide/forecast` usage.
    -- TPXO9-atlas-v5 is deprecated for public API users. It remains an operator rollback store only and is documented in deployment/operator notes.
    -- `conf/start_app.sh` made robust for PM2 non-interactive environments by resolving gunicorn through `GUNICORN_BIN`, `uv run`, PATH, or the VM24 py311 fallback.

#### ver 0.3.2 / API v1.1.0 (deployed and tagged 2026-11-03) Shared Dask mutual TLS

    -- The Dask client connects only over mutual TLS to a loopback scheduler (`tls://` with a loopback IP, plus CA, client certificate, and key, with `require_encryption=True`); missing, partial, or mismatched settings or a non-loopback address create no client instead of falling back to plaintext, and the API keeps serving.
    -- `conf/start_app.sh` exports the VM24 Tide Dask TLS identity and runs only an explicit absolute `GUNICORN_BIN` or the VM24 py311 Gunicorn; the `uv run` and PATH fallbacks are removed, so a PM2 start never triggers a `uv` environment sync.
    -- Rollback now stays on the current runtime and switches stores by an absolute `TIDE_ZARR_PATH`; the pre-v0.3.0 checkout is no longer a standard rollback path.
    -- Operator scripts: `conf/replace_runtime_files.sh` deploys or restores the runtime manifest by hash-verified atomic renames, one per file (not one transaction; a failure between them is recovered with `restore`), `conf/pm2_restart_check.sh` restarts `tide` with its stored environment and verifies the restart took effect, and `conf/https_smoke.sh` runs a fail-fast HTTPS smoke with certificate verification.
    -- `conf/py311_zarr_align.sh` (prepare/apply/rollback) aligned the shared VM24 py311 Zarr 2.18.6 to 2.18.7 from hash-pinned offline wheels on 2026-11-03; only the zarr line changed in the package freeze, and the py311 test suite passed.
    -- Stop-first Zarr maintenance ran on VM24 on 2026-11-03: `conf/pm2_app_lifecycle.sh` stopped or started each PM2 app with process-tree and stability checks, `conf/dask_scheduler_check.sh` verified drain/readiness, root `conf/py311_quiescent.sh` confirmed no process used py311, and `conf/py311_zarr_state.sh` verified package state before and after. Rollback was not exercised.
    -- `pm2_app_lifecycle.sh` reads the PM2 5.4.2 `jlist` entry of an app loaded as stopped from a dump, which has no `pid` (found on VM24 in a read-only preflight, where it blocked every mode): every mode now accepts only `online` with a positive integer PID, `stopped` with PID 0 or no or a null `pid` (read as 0), and `errored` with PID 0. Any other pair (including `launching` or `stopping` with PID 0, or stopped with a PID), an unknown status, or a malformed entry fails the read before any pm2 action; `launching` and `stopping` are waited through only for the target app, while polling for the script's own stop or restart of it; any other app in a transition fails the read even then.
