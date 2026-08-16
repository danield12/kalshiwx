# Chicago supplemental-data downloads

These commands download raw public products and write a JSON metadata sidecar
next to every file. The sidecar records the URL, fetch-completion time, byte
count, SHA-256 checksum, upstream modification time when available, and the
product-specific cycle/valid-time metadata.

The downloaders use only the Python standard library. Decoding GRIB2 and
NetCDF into Chicago point or regional features is a later, versioned step.

## NBM

Download the 12Z CONUS core fields needed through the end of the Chicago
climate day:

```bash
.venv/bin/python scripts/download_nbm.py \
  --init 2026-07-15T12:00Z \
  --forecast-hours 1-18 \
  --output-dir data/supplemental/nbm
```

CONUS core GRIB files are large. Use `--indexes-only` to verify availability
and inspect the GRIB inventory before downloading full files.

The historical orchestrator retains the seven existing core fields on 64x64
fine/context patches. Requested secondary fields use 24x24 patches with the
same approximate spatial extents:

- from the 2020-09-29 12Z cycle: apparent temperature, 1-hour probability of at least
  0.254 mm precipitation, downward shortwave solar radiation, and mixing height;
- from 2023-01-17: AWC primary, secondary, tertiary, and cirrus cloud coverage;
- from the 2026-05-04 12Z cycle: precipitable water and snow depth.

Total cloud cover remains in the full-resolution core block. These start dates
reflect the actual indexed CONUS archive, so older feature families remain
usable instead of being dropped to match the newest schema. NBM does not
publish a CONUS MSLP grid; the retained NBP station product contains SLP

## HRRR snow depth

The dedicated snow pipeline fills the long pre-NBM-snow period from NOAA's
HRRR archive. It range-downloads only `SNOD:surface` from forecast hours 0
through 18 for the 00Z low lane and 12Z high lane. Each cycle is extracted into
24x24 station-centred grids at 4 km and 16 km spacing for all 20 sites, packed
as metres in int16/Zstd stores, verified, and then has its GRIB messages and
indexes deleted. Snow uses 1 mm precision with a 32 m packing offset, giving
approximately -0.767 to 64.767 m of representable headroom while reserving the
int16 missing sentinel. The compact full-range estimate is about 5.50 GB.

Historical S3 `Last-Modified` values can reflect an archive migration rather
than the original operational publication. To avoid treating those values as
decision-time evidence, this pipeline applies a documented conservative
availability time of initialization plus 105 minutes. That is earlier than the
02Z and 14Z decision cutoffs but later than normal completion of the requested
HRRR cycle. The actual local fetch time is retained separately as
`ingested_at`.

Validate the full plan without downloading:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/download_hrrr_snow.py \
  --start-date 2019-08-24 --end-date 2026-07-12 --dry-run
~~~

Run a one-site, one-lane, three-hour smoke test first:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/download_hrrr_snow.py \
  --start-date 2019-08-24 --end-date 2019-08-24 \
  --data-root /tmp/kalshiwx-hrrr-snow-smoke \
  --site chicago --lane low --forecast-hours 0-2 --patch fine \
  --stop-on-error
~~~

Start the complete resumable download independently of VS Code/Codex:

~~~bash
./scripts/start_hrrr_snow_download.sh
~~~

Follow it without attaching, or attach interactively:

~~~bash
tail -f artifacts/logs/hrrr-snow.log
tmux attach-session -t kalshiwx-hrrr-snow
~~~

The checkpoint is
`data/backfill/hrrr-snow-v2-2019-08-24-2026-07-12.json`. If the process or
host stops, run the same command again: verified cycle tasks are skipped and
failed tasks are retried. A normal detached session disappears when its
command finishes; the checkpoint's top-level `status` and the end of the log
then show whether it completed cleanly.

After the download finishes, rebuild the lazy fusion metadata so every model
sees the new HRRR blocks:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/prepare_all_site_training.py \
  --rebuild-fusion --site-workers 4
PYTHONPATH=src .venv/bin/python scripts/check_training_readiness.py
~~~

Do not add `--require-ingested-by-decision` for a historical archive replay:
the files were necessarily fetched after their old decision dates. The fusion
join still enforces the recorded 105-minute public-availability policy.

## LAMP/GLMP

Download gridded temperature, dewpoint, sky, and wind guidance from the 13:30Z
cycle:

```bash
.venv/bin/python scripts/download_lamp.py \
  --init 2026-07-15T13:30Z \
  --element t --element td --element sky \
  --element wdir --element wspd --element wgst
```

The command will return HTTP 404 if a requested cycle has not actually been
published yet. That failure is useful: production polling should record the
first successful receipt rather than assuming nominal issue time equals
availability time.

## NDFD

Capture the latest operational CONUS maximum, minimum, and hourly temperature
files:

```bash
.venv/bin/python scripts/download_ndfd.py \
  --element maxt --element mint --element temp \
  --period VP.001-003
```

NDFD operational keys are overwritten as forecasts update, so every run is
stored in a timestamped capture directory. Run this at each forecast lane and
retain every capture rather than replacing the earlier file.

## GOES satellite

GOES-19 became operational GOES-East in April 2025. Use GOES-16 for earlier
Chicago history and GOES-19 for current collection.

```bash
.venv/bin/python scripts/download_goes.py \
  --start 2026-07-15T06:00Z --end 2026-07-15T14:00Z \
  --satellite 19 --product ABI-L2-ACMC --every-minutes 15
```

Useful follow-on products include `ABI-L2-LSTC` for land-surface temperature,
`ABI-L2-CODC` for cloud optical depth, and `ABI-L2-DSRF` for downward
shortwave radiation. Product availability and spatial coverage differ, so
download each as a separate immutable feature block.

## Nearby stations

The default network contains ORD, PWK, DPA, ARR, UGN, GYY, and RFD:

```bash
.venv/bin/python scripts/download_nearby_stations.py \
  --start 2026-07-15T05:55Z --end 2026-07-15T14:00Z \
  --output data/supplemental/nearby/20260715T1400Z.csv
```

Override the network by repeating `--station`, for example
`--station ORD=IL_ASOS --station GYY=IN_ASOS`. Historical IEM data does not
prove what was received in real time, so its metadata is explicitly marked as
historical archive data. Prospective collection time is the trustworthy
availability timestamp.

## Historical all-site backfill

The historical orchestrator always uses all 20 Kalshi sites. Production
configuration rejects a station subset, so a partial run cannot accidentally be
mistaken for the complete feature archive.

First run the no-download storage plan:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/backfill_historical.py \
  --start-date 2019-08-24 --end-date 2026-07-12 \
  --max-storage-gb 900 --reserve-free-gb 50 --dry-run
~~~

Then verify one real day before starting the resumable full run:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/backfill_historical.py \
  --start-date 2019-08-24 --end-date 2026-07-12 \
  --max-storage-gb 900 --reserve-free-gb 50 --max-days 1
~~~

Remove only the final `--max-days 1` argument to continue the entire range:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/backfill_historical.py \
  --start-date 2019-08-24 --end-date 2026-07-12 \
  --download-workers 6 \
  --nbm-task-workers 4 \
  --guidance-download-workers 4 \
  --goes-download-workers 3 \
  --ndfd-download-workers 2 \
  --max-storage-gb 900 --reserve-free-gb 50
~~~

The state file is
`data/backfill/2019-08-24-2026-07-12.json`. Verified tasks are skipped on
restart; failed tasks are retried. Every allocation is checked against both the
900 GB absolute cap and the 50 GB free-space reserve.

When restarting at a known frontier, `--resume-from-date YYYY-MM-DD` skips older
failed tasks for that invocation without changing the checkpoint identity or
discarding their recorded errors.

`--download-workers` controls concurrent NBM forecast-hour index and selected-message
requests within each spatial task. `--nbm-task-workers` runs independent NBM
core and auxiliary tasks together, allowing their extraction work to use multiple
CPU cores in isolated worker processes; use `1` to restore the original per-day
NBM task ordering. Checkpoint writes remain serialized on the orchestrator thread.

`--guidance-download-workers` batches independent NBM station-text products,
`--goes-download-workers` bounds concurrent satellite granules within each window,
and `--ndfd-download-workers` allows the high and low lanes to run together.
The defaults (`1`, `4`, `3`, and `2` for NBM tasks, guidance, GOES, and NDFD)
are conservative for an 8-vCPU, 31 GiB VM. Whole-day processing remains serial.

Storage is bounded within each cycle:

- NBM downloads only selected GRIB byte ranges, writes int16/Zstd Zarr patches,
  verifies every site/patch row, records checksums, then deletes both selected
  GRIBs and indexes.
  It also downloads all five official station-text products (`NBH`, `NBS`,
  `NBE`, `NBX`, and `NBP`) for 00Z/01Z/12Z/13Z. Every element row found in
  each product is retained dynamically for the 20 settlement sites, including
  spread, quantiles, precipitation, visibility/ceiling, solar, and mixed-layer
  guidance; each full source file is deleted immediately after verified Parquet.
  Daily AWS text objects were verified from 2020-05-18 onward. The 01Z/13Z
  products use NOAA's special early-release timing for the low/high decision lanes.
- GOES lists the archive first and holds only one NetCDF granule on disk. It
  samples fine/context patches, records provenance, and deletes that granule
  before downloading the next.
- Nearby ASOS uses one daily union request, writes Zstd Parquet, verifies its
  row count and embedded raw checksum, and deletes the CSV.
- NDFD selects the latest dated full-CONUS WMO maximum grid before 14Z and
  minimum grid before 02Z, writes int16/Zstd patches for all sites, then deletes
  each GRIB. Dates before 2020-04-16 use NCEI THREDDS headers
  YGUZ98/YHUZ98; later dates use AWS headers YGUZ88/YHUZ88.
  NCEI's later archive-modified timestamp is not treated as operational
  availability; the WMO product timestamp is retained as an explicit proxy.
- NOAA's monthly station LMP bulletin archive is downloaded for the 01:30Z,
  12:30Z, and 13:30Z decision lanes. The parser retains every three-character
  element code present for all 20 date-valid settlement stations rather than a
  hard-coded subset, writes Zstd Parquet, and deletes the monthly gzip.

The full-range dry run on this filesystem estimated a 414.46 GB conservative
compact-feature upper bound, versus 435.3 GB of permitted growth under the two
guards. Actual ASOS compression on the all-site 2019-08-24 smoke test reduced a
6.15 MB CSV with 30,944 rows to a verified 0.66 MB Parquet file.

Metadata handling follows the upstream formats rather than display names. IEM
station GeoJSON is parsed as longitude/latitude coordinate order, selection uses
`network:sid`, archive begin/end dates are enforced, and the latitude,
longitude, and elevation returned with each observation are retained. This is
important because NOAA's station-history system documents identifier, name,
location, elevation, and equipment changes. GOES routing follows the operational
GOES-16/17, GOES-16/18, and GOES-19/18 eras and reads each NetCDF file's own
fixed-grid projection parameters.
The stable GOES feature contract always contains binary cloud mask; the richer
`ACM` and `Cloud_Probabilities` channels added in later product versions are
explicitly masked for older files rather than synthesized.

Primary documentation:
[NBM NODD archive](https://registry.opendata.aws/noaa-nbm/),
[HRRR NODD archive](https://registry.opendata.aws/noaa-hrrr-pds/),
[NBM weather elements](https://vlab.noaa.gov/web/mdl/nbm-weather-elements),
[NBM text archives](https://vlab.noaa.gov/web/mdl/nbm-text-archives),
[NBM text products](https://vlab.noaa.gov/web/mdl/nbm-text-products),
[LMP bulletin archive](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins-year),
[GOES NODD archive and satellite buckets](https://registry.opendata.aws/noaa-goes/),
[GOES operational transitions](https://goes-r.noaa.gov/),
[IEM ASOS request API](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help=),
[NCEI station histories](https://www.ncei.noaa.gov/access/homr/reports),
[NCEI NDFD historical access](https://www.ncei.noaa.gov/products/weather-climate-models/national-digital-forecast-database),
and the
[NDFD WMO archive layout](https://registry.opendata.aws/noaa-ndfd/).

## All-source patch-fusion datasets and tuning

The v2 fusion builder is lazy by default: it stores the compact base tensor and
point-in-time selection metadata while reading patch batches directly from the existing
Zarr shards during training. It auto-discovers every production gridded feature block
under `data/features/patches`: NBM core and every auxiliary family, the
lane-matched HRRR snow-depth sequence, the lane-matched GOES window across
satellite transitions, and lane-matched NDFD maximum/minimum guidance. It also
appends every NBM station-text and LMP element (numeric and categorical) and
engineered nearby-ASOS fields to the common valid-time base
sequence. Source identifiers, checksums, raw METAR strings that duplicate parsed fields, and other provenance-only
columns remain metadata rather than model predictors.

Missing-era products are retained as masked inputs. By default, only the NBM
core fine/context blocks determine sample eligibility, so newer auxiliary
families do not discard the older training archive. A block with zero training-period
coverage is recorded but held out of both models until a later training window contains
real examples; this prevents an untrained CNN branch from activating only in test data.

The canonical builder is the all-site preparation command below. It creates
both high and low datasets for every configured settlement site, reuses
completed outputs, and maintains one readiness manifest.

Both model families consume all patch blocks. XGBoost uses the deterministic
mask-aware spatial summaries for every time/channel/block, while the CNN uses
one learned 3-D encoder per block.

Run the fixed baseline configuration with zero tuning trials, or request a
reproducible random search. Hyperparameters are selected only on the
chronological validation period; the test period is not used for selection.

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_all_patch_fusion.py \
  --target both \
  --xgb-tune-trials 30 \
  --cnn-tune-trials 12
~~~

The XGBoost search covers tree count/depth, learning rate, child weight,
row/column subsampling, and L1/L2 regularization. The CNN search covers temporal,
patch, and fusion widths, dropout, learning rate, weight decay, and batch size.
Every trial and the selected parameters are written into `metrics.json`.

Before committing this host to the CNN walk-forward run, benchmark the real
production data path:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_cnn.py
~~~

The benchmark opens one representative lazy patch dataset, fits normalization
on a small set of samples spread across the training period, and executes the
production forward, Gaussian-loss, backward, gradient-clipping, optimizer, and
evaluation paths. It also counts the exact 40-lane by three-fold inventory and
projects sequential wall time at 10, 20, and 60 epochs. The report is written to
`artifacts/benchmarks/cnn-feasibility.json`; it does not write or replace a
trained-model checkpoint. Its projection is a planning estimate and does not
credit early stopping.

Run it independently of VS Code/Codex with a live log:

~~~bash
mkdir -p artifacts/logs
tmux new-session -d -s kalshiwx-cnn-benchmark \
  "cd /home/dan/kalshiwx && set -o pipefail && env PYTHONPATH=src .venv/bin/python scripts/benchmark_cnn.py 2>&1 | tee artifacts/logs/cnn-benchmark.log"

tail -F artifacts/logs/cnn-benchmark.log
tmux attach -t kalshiwx-cnn-benchmark
~~~

Use `Ctrl-b d` to detach without stopping it. For a quick dataset/split count
that does not open the Zarr payload stores, add `--inventory-only`.

## All-site Kalshi quote backfill and training preparation

Download finalized decision-time quotes for every discovered high/low series at
all 20 settlement sites. The downloader checkpoints each site/lane, deduplicates
replacement series, and resumes completed dates:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/download_kalshi_backtest.py \
  --download-workers 6 \
  --date-workers 2
~~~

High-temperature snapshots use 14Z and low-temperature snapshots use 02Z.
Market dates come from the event ticker before `occurrence_datetime`, because
some series publish a next-day settlement timestamp in the latter field.
Outputs are written to `data/kalshi/backtest/<site>-<kind>.json`; both backtest
scripts accept this resumable envelope.

Download the approved public microstructure archive after the quote caches have
identified every replacement series:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/download_kalshi_microstructure.py \
  --market-workers 6 \
  --newest-first
~~~

For every market date, this captures one-minute bid, ask, and trade-price OHLC,
volume, open interest, and every public trade in a six-hour-before through
two-hour-after decision window. High windows center on 14Z and low windows on
02Z. Historical/current API routing follows Kalshi's cutoff endpoint. Output is
date-partitioned Zstd Parquet under
`data/kalshi/microstructure/<site>/<kind>/{candles,trades}/<year>/`, with an
atomic manifest, row counts, byte sizes, and SHA-256 checksums. Empty but
successfully queried partitions are retained, so resume does not repeatedly
request illiquid markets.

Use `--max-dates 1 --location chicago --target high` for a bounded smoke test.
Run the structural checker frequently, and add the checksum option for a full
archive audit:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/check_kalshi_microstructure.py
PYTHONPATH=src .venv/bin/python scripts/check_kalshi_microstructure.py \
  --verify-checksums --require-all-quote-dates
~~~

The full job can run independently of VS Code/Codex in a detached `tmux`
session. The host machine still needs to remain powered on:

~~~bash
scripts/start_kalshi_microstructure_download.sh
tail -f artifacts/logs/kalshi-microstructure.log
~~~

Reconnect later with `tmux attach -t kalshi-microstructure`. Rerunning the
launcher is safe: it detects the existing session, and the downloader itself
skips every manifest-complete date.

Early-exit research uses a separate, complete market-lifetime archive. It does
not overwrite the original decision-window data:

~~~bash
scripts/start_kalshi_full_market_download.sh
tail -f artifacts/logs/kalshi-full-market.log

PYTHONPATH=src .venv/bin/python scripts/check_kalshi_microstructure.py \
  --microstructure-dir data/kalshi/microstructure-full \
  --require-window-mode market_lifetime \
  --require-all-quote-dates
~~~

This mode requests each finalized contract from its exchange `open_time`
through `close_time`, records the exact per-ticker bounds in each date
manifest, and validates rows against those bounds. It retains one-minute
candles and public trades; Kalshi's historical API does not provide historical
full order-book depth. The same 900 GB cap and 50 GB free-space reserve apply.

Repair non-verified ASOS dates in the existing historical checkpoint without
redownloading verified days:

~~~bash
scripts/start_asos_gap_repair.sh
tail -f artifacts/logs/asos-gap-repair.log
~~~

After the raw archive is complete, build the compact point-in-time execution
index consumed by profitability experiments:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/download_kalshi_fee_schedules.py
PYTHONPATH=src .venv/bin/python scripts/prepare_kalshi_profitability.py
~~~

The preparer uses only candles and trades timestamped at or before 14Z for
highs and 02Z for lows. For each contract it records the latest executable
bid/ask, quote age, spread, open interest, pre-decision candle volume, and
trailing-hour trade count/contract volume. It verifies every row against the
decision-quote cache and checkpoints one small Zstd Parquet index per lane
under `data/kalshi/profitability-microstructure/`.
The fee downloader freezes current series metadata plus every historical change
returned by Kalshi's public fee-change endpoint. The experiment preflight
requires both archives and verifies their coverage and checksums.

Prepare cutoff-safe base tensors and lazy patch-fusion metadata for every
site/lane without fitting models:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/prepare_all_site_training.py \
  --site-workers 4
~~~

The tensorizer converts each NWS CLI calendar date through the station's local
standard-time boundary (05Z Eastern, 06Z Central, 07Z Mountain/Phoenix, and 08Z
Pacific). The research timeline extends earlier where needed to retain the
fixed 06Z/high and prior-day 18Z/low observation bundles. Patch-store discovery
is cached once per worker and high/low lane during the all-site run.

After `preparation-manifest.json` lists all requested datasets as ready, launch
the settlement audit. It compares every downloaded finalized contract with the
local CLI label, records missing/unsupported cases, and creates the conflict-date
exclusion file consumed by training:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/audit_kalshi_settlements.py
~~~

Run the preflight checker at any time. It reports incomplete lanes while
preparation is active and exits successfully only when all 40 datasets, all 40
quote caches, the audit, and model dependencies are ready:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/check_training_readiness.py
~~~

Start with the inexpensive XGBoost baseline across every lane:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_prepared_sites.py \
  --model xgboost_summary
~~~

After reviewing baseline validation results, the resumable per-site loop can fit
the CNN and perform tuning into a separate model directory:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_prepared_sites.py \
  --output-dir artifacts/all-sites-cnn-model-v1 \
  --model cnn \
  --cnn-tune-trials 12
~~~

An existing `metrics.json` skips that site/lane unless `--force` is supplied.
Every model records the excluded dates and audit path in its metrics. Training
fails closed if the audit is absent. A lane containing a different completed
model is not silently skipped or overwritten: choose another output directory,
or explicitly repeat all desired `--model` arguments with `--force`.

## Leakage-safe experiment pipelines

The experiment framework separates four chronological roles:

- weather-model training through 2021, 2022, or 2023;
- 2022 meta-model and stack fitting;
- 2023 probability calibration and market correction;
- 2024 strategy, regime, and edge-threshold selection;
- one locked 2025+ test evaluation for the validation winner.

Build the three expanding prediction folds after all prepared datasets pass
preflight:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/check_training_readiness.py

PYTHONPATH=src .venv/bin/python scripts/train_walk_forward.py \
  --model xgboost_summary
~~~

The fold outputs are `fold-2022`, `fold-2023`, and `fold-2024`. Training is
resumable by lane. To test forecast-error correction instead of absolute
temperature, use a separate output root:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_walk_forward.py \
  --output-dir artifacts/walk-forward-residual \
  --model xgboost_summary \
  --target-transform baseline_residual
~~~

CNN experiments should also use a separate root unless XGBoost and CNN are
requested together from the start. The CNN writes a row-specific sigma; the
`learned_sigma` calibrator fits a bias and one scale factor on 2023 before using
that uncertainty.

After the three CNN folds are complete, build the locked final model separately:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_walk_forward.py \
  --output-dir artifacts/walk-forward-cnn-v1 \
  --model cnn \
  --cnn-tune-trials 0

PYTHONPATH=src .venv/bin/python scripts/train_final_cnn.py \
  --selection-root artifacts/walk-forward-cnn-v1 \
  --output-dir artifacts/final-cnn-v1
~~~

For each site/high-low lane, the final-refit command selects the configuration
with the lowest mean validation RMSE across the 2022, 2023, and 2024 folds. It
uses the median best epoch for that configuration, freezes both choices, and
then trains a new model on every eligible row through 2024-12-31. There is no
validation or early-stopping pass during this refit. Only dates from 2025 onward
are predicted and scored. Selection JSON, its source fold metrics, the fixed
epoch count, and the frozen parameters are retained with each checkpoint.

Do not point `--selection-root` at folds that used 2025 data. The command rejects
validation cutoffs after 2024 and refuses a `--refit-end` after 2024-12-31. The
current CNN is lane-specific: it fits a separate network for every location and
high/low target. It is not a pooled network and has no location embedding.

## Pooled all-site CNN with location embeddings

The pooled CNN shares every temporal and spatial encoder across all 20 sites and
appends a learned location embedding before the fusion head. High and low remain
separate pooled models because their observation schedules and station-sequence
lengths differ. Within each target, short site-to-site sequence-length differences
are padded with masked values and do not become synthetic weather observations.

Benchmark the exact pooled production path before training:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_pooled_cnn.py --target high
PYTHONPATH=src .venv/bin/python scripts/benchmark_pooled_cnn.py --target low
~~~

Each benchmark opens all 20 lazy datasets for its target, samples normalization
from every site, and executes the production forward, Gaussian loss, backward,
gradient clipping, optimizer, and evaluation paths. It projects 50, 75, and 100
epochs and writes target-specific reports below `artifacts/benchmarks/`.
If cold archive validation is the bottleneck, add `--compute-only` to use the
exact saved tensor schemas and exact row inventory while excluding lazy-store
I/O and normalization. Compute-only projections are strict lower bounds and are
labelled as such in the report.

On the current 8-core CPU host, the production-shape compute reports measured
about 0.65 seconds per high batch and 0.63 seconds per low batch at batch size
four. Training both targets has a compute-only lower bound of roughly 5.7 days
for 50 epochs, 8.5 days for 75, and 11.3 days for 100. The exact-data benchmark
also established a cold-start lower bound above 15 minutes before its first
batch. Use CUDA for the full run if available; these CPU projections exclude
additional patch reads and full normalization.

Train both pooled models for the default 75 epochs, or choose any fixed count from
50 through 100:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_pooled_cnn.py \
  --target both \
  --epochs 75 \
  --location-embedding-dim 16 \
  --output-dir artifacts/pooled-cnn-v1
~~~

The fit uses every eligible row through 2024-12-31, does not run early stopping
against 2025+, and evaluates only later rows. A training-loss stopgap is enabled
by default: after at least 20 epochs, training stops when Gaussian NLL has not
improved by `1e-4` for eight epochs, and the best training-loss checkpoint is
restored. Configure it with `--early-stop-patience`, `--early-stop-min-delta`,
and `--early-stop-min-epochs`; set patience to zero to force every requested
epoch. This monitor never reads 2025+ labels during fitting. The 50/75/100 epoch
benchmark projections therefore remain conservative upper bounds.

An atomic epoch-zero checkpoint is written as soon as normalization and model
initialization finish, then replaced after every epoch. Checkpoints retain the
ordered site vocabulary because each list position is the embedding index.
Metrics record requested/completed epochs, the stop reason, the best training
NLL, combined evaluation, each calendar year, and each site. Use a separate
output root when changing the epoch count or architecture.

Two pooled models are available without additional data. The first trains one
site-balanced XGBoost model directly from canonical compact weather features
across all 40 lanes:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/train_pooled_weather.py
~~~

When XGBoost and CNN columns coexist in one walk-forward root, fit nonnegative
lane-specific stack weights using only 2022:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/build_stacked_predictions.py
~~~

The full residual-versus-absolute CNN selection and city ensemble can be run as
one resumable pipeline:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/run_cnn_ensemble_pipeline.py \
  --epochs 100 \
  --device cuda
~~~

This driver trains pooled selection folds ending in 2021, 2022, and 2023. It
scores only the following 2022, 2023, and 2024 calendar years, respectively,
and chooses one target transform by sample-weighted RMSE. It then validates and
reuses the matching completed XGBoost walk-forward root, trains only the
city-wise CNN folds, final-refits each city CNN through 2024, fits nonnegative
lane weights on 2022, and applies those frozen weights to later folds. The
prediction merge requires identical dates, observations, and ensemble
baselines between the separately trained model roots. Neither transform
selection nor stack fitting uses 2025+ labels. The final predictor inventory
and held-out metrics are written below
`artifacts/stacked-selected-cnn-xgb-v1/`. Residual pooled runs reuse the
matching absolute run's base and patch normalization, refit only the target
moments, and record that source path in checkpoints and metrics.

Large lazy patch tensors can be staged into packed, sample-major contiguous
cache files. These retain the source `int16` values and missing-value sentinel,
are fingerprinted from the ordered source record IDs, and are memory-mapped by
DataLoader workers. The pipeline enables this for pooled and city CNNs,
processes one target kind at a time, and deletes each completed target cache
unless `--keep-contiguous-cache` is supplied. Four persistent workers feed
pooled training. City lanes use a bounded two-process scheduler, two workers
per process, and two Torch CPU threads per process. Loader and job counts
remain command-line configurable.

Validate the prediction roles before running strategy selection:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/check_experiment_readiness.py \
  --model-column xgboost_summary
~~~

Run the all-site experiment matrix:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/run_experiment_matrix.py \
  --model-column xgboost_summary \
  --calibrator gaussian \
  --calibrator conditional_empirical \
  --calibrator quantile_xgboost \
  --calibrator discrete_xgboost
~~~

The matrix uses the prepared microstructure execution index by default. It
chooses the newest point-in-time quote when the raw archive and earlier quote
capture differ, rejects quotes more than one hour old, and exposes optional
liquidity guards:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/run_experiment_matrix.py \
  --model-column xgboost_summary \
  --max-bid-ask-spread 0.10 \
  --min-recent-trade-contracts 1 \
  --fee-mode kalshi-taker \
  --slippage-dollars 0.01
~~~

Taker fees use Kalshi's series multiplier and rounded-up quadratic formula
`multiplier * 0.07 * contracts * execution_price * (1 - execution_price)`.
Maker fees use `0.0175` only for a `quadratic_with_maker_fees` series; ordinary
`quadratic` weather series resolve to zero maker fee. `--fee-rate` is an
explicit override. Slippage changes the simulated execution price before the
fee is calculated. All archived weather asks are cent-priced and sizing uses
whole contracts, so the per-order net debit remains cent-aligned; future
subpenny/fractional experiments will require Kalshi's fill-level centicent
rounding accumulator. Outputs report gross P&L, fees, slippage attribution,
capital deployed, and net P&L separately. Historical top-of-book candles do
not prove depth or maker queue position, so the one-contract taker baseline
remains the most defensible default.

The matrix supports:

- Gaussian residual, conditional empirical, quantile-XGBoost, trained discrete
  residual-PMF, and calibrated CNN-sigma distributions;
- geometric model/market pools and a learned logistic market-error correction;
- fixed and uncertainty-scaled shrinkage toward the market;
- every-contract, best-event, best-site/day, and best-global/day selection;
- disagreement, uncertainty, central-price, and tail-price regime gates;
- validation-selected edge thresholds using net P&L, mean daily P&L, or the
  lower daily bootstrap confidence bound;
- one-contract, fixed-risk, and capped fractional-Kelly sizing;
- site, approximate weather-cluster, daily trade, and daily capital limits;
- taker/maker/fixed/no-fee cost modes and configurable slippage.

Each configuration is scored on 2024. Only the winner is settled and summarized
on 2025+, preventing repeated inspection of test P&L. Outputs include the full
validation ranking, threshold trials, calibration scores, the winning
validation/test candidates and trades, an experiment configuration, and
provenance.

Once the complete market archive is ready, select an early-exit policy on 2024
and evaluate only that winner on locked 2025+ trades:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/run_experiment_matrix.py \
  --model-column xgboost_summary
PYTHONPATH=src .venv/bin/python scripts/backtest_dynamic_exits.py
~~~

The exit grid includes hold-to-settlement, fixed stop loss, trailing stop,
take-profit, and ASOS-informed probability deterioration. It sells at the
displayed one-minute bid minus configurable exit slippage, charges the original
entry fee and a separately rounded exit order fee, and reports the incremental
P&L versus holding. ASOS reports receive a configurable ten-minute availability
delay. The weather update conditions the original temperature distribution on
the observed daily extreme; it is intentionally labeled as an approximation,
not a full intraday rerun of the weather model. Incomplete full-market or ASOS
coverage fails closed rather than producing a partial, survivorship-biased
result.

`kalshiwx.execution_replay` contains order-book snapshot/delta reconstruction,
multi-level taker fills, sequence-gap validation, and a deliberately
conservative trade-through maker-fill rule. It is ready for prospective logs,
but no order-book or additional-decision-time downloader is installed without
explicit approval.

## Alternative edge and entry experiments

The alternative edge lab combines the four aligned walk-forward probability
sources (`baseline`, absolute-target snow, residual-target snow, and pooled
weather) and evaluates them chronologically. It includes individual and
mean/median/conservative consensus forecasts, a nonlinear market-error model,
confidence penalties, return-on-capital and standardized edge, probability-curve
residuals, daily and weather-cluster ranking, liquidity and regime gates,
complete-set/complement arbitrage, and one-to-three-cent slippage stress.

The split is fixed: 2022 calibrates each forecast distribution, 2023 trains the
nonlinear corrector, 2024 selects configurations, and 2025+ is reported as
exploratory because it has already been inspected. August 2026 onward is the
new prospective period. Results include rounded taker fees, explicit slippage,
capital deployed, drawdown, daily bootstrap intervals, and paired daily P&L
against the previous edge winner.

Run the edge experiments in the foreground:

~~~bash
PYTHONPATH=src .venv/bin/python scripts/run_edge_strategy_experiments.py
~~~

Or start the same sequence in a detached tmux session:

~~~bash
bash scripts/start_edge_strategy_experiments.sh
tail -f artifacts/logs/edge-strategy-experiments.log
~~~

Primary outputs are under `artifacts/experiments/edge-strategies-v1`.
