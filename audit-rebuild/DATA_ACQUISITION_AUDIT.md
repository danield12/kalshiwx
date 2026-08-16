# Leakage-safe data acquisition audit

> **Superseded acquisition plan.** The BUFKIT/ASOS/parsed-CLI backbone below is
> preserved only as a historical audit record and is not trainable primary
> data. The current leakage-safe plan is the BUFKIT + authenticated raw-AFOS
> proxy corpus in `STREAMING_TEMPORAL_PROTOCOL.md` and
> `TRAINING_EXECUTION_PLAN.md`; historical ASOS is excluded from primary
> tensors/readiness, and the NWS label is explicitly not exchange-exact.

Audit snapshot: 2026-08-13, America/New_York. This document covers only public,
read-only historical acquisition and local training artifacts. None of these
commands can submit a Kalshi order.

## Decision

The full supplied spatial experiment cannot fit on this machine's internal
disk. The existing all-source dry run estimates **420.248 GB** of compact
supplemental weather features before the point-profile backbone, HRRR snow,
market replay, checkpoints, or model artifacts. At audit time the data volume
had 75.2 GB free, of which only 25.2 GB could be added while preserving the
configured 50 GB reserve.

The largest defensible internal-disk experiment is therefore staged:

1. compile the full 2019-08-24 through 2026-08-12 BUFKIT/ASOS/CLI point
   backbone into streaming shards (estimated 6.365 GB final, 1.610 GB bounded
   peak transient);
2. capture fixed-window Kalshi quotes/trades (measured projection about 0.70 GB
   final, with several-fold headroom required);
3. add compact HRRR snow patches (5.573 GB);
4. only if the measured sizes still leave the 50 GB reserve, add LAMP and NDFD
   (6.930 GB combined).

The nominal sum is about **19.65 GB** of new durable data. That leaves only
about 5.57 GB above the reserve at the audit snapshot, so every later stage must
recheck actual free space. NBM station text (27.336 GB), nearby ASOS spatial
context (25.460 GB), NBM grids (200+ GB without text), and GOES (160.180 GB)
cannot be added to this plan. A dedicated external volume with at least 500 GB
free is required; a 1 TB SSD is the practical choice for the complete theory.

This internal-disk plan can test the point-profile/weather-edge thesis. It does
**not** reproduce the full multi-patch CNN thesis, because that requires the
NBM/GOES spatial blocks.

## Machine and dry-run evidence

- Filesystem: 494,332,366,848 bytes total; 75,222,294,528 bytes free at the
  latest check.
- Guard: 50,000,000,000 bytes must remain free, leaving 25,222,294,528 bytes
  of permitted growth.
- Repository including its environment: about 1.8 GB.
- Python environment now contains NumPy, pandas, PyArrow, scikit-learn,
  XGBoost, PyTorch, xarray, Zarr, numcodecs, cfgrib/ecCodes, pyproj, and
  netCDF4.
- Date range: 2,546 dates and 50,920 site-dates across 20 settlement sites.
- Streaming plan: 364 seven-day chunks.

The original all-source dry run reports:

| Durable block | Conservative compact upper bound |
|---|---:|
| NBM core grids | 177,041,571,840 bytes |
| NBM auxiliary base | 14,226,554,880 bytes |
| NBM auxiliary cloud | 8,652,718,080 bytes |
| NBM auxiliary hydro | 335,093,760 bytes |
| NBM station text | 27,336,000,000 bytes |
| GOES ABI cloud patches | 160,180,469,760 bytes |
| Nearby ASOS | 25,460,000,000 bytes |
| LAMP | 5,346,600,000 bytes |
| NDFD | 1,668,546,560 bytes |
| **All supplemental blocks** | **420,247,554,880 bytes** |
| HRRR snow (separate pipeline) | 5,572,684,800 bytes |

These are durable-storage upper bounds, not guaranteed network-transfer
counts. Some pipelines download a larger transient object, extract compact
patches, verify them, and delete only that explicit transient. GOES is the
clearest example: the full range has roughly 162,944 sampled granule slots and
the implementation downloads one NetCDF granule at a time. Network traffic and
runtime can materially exceed final compact bytes.

## Streaming point-profile compiler

`src/kalshiwx/streaming_core.py` wraps the existing proven backfill and feature
extractor without changing their feature definitions. For each bounded chunk
it:

1. caches each authentic annual CLI response with byte count, SHA-256, fetch
   time, provider, station, and year;
2. invokes the existing BUFKIT/ASOS/CLI backfill against an isolated transient
   SQLite database and raw archive;
3. retries only incomplete site-dates classified as transient-network or
   indeterminate, reusing complete database rows and already downloaded raw
   files; definite 404/data absence is retained and not disguised as a retry;
4. checkpoints SQLite and inventories every durable raw input with SHA-256;
   SQLite-owned `-wal`, `-shm`, and `-journal` coordination files are excluded;
5. extracts both canonical high and low tensors with the existing 528-feature
   schema;
6. atomically writes and reopens each compressed shard, validating schema,
   identity, lane, shapes, sorted unique dates, finite target/baseline values,
   source-inventory hash, bytes, and checksum;
7. atomically writes and verifies the chunk manifest;
8. only after every shard passes verification, deletes the exact marked direct
   child under the configured transient root.

Restarting the same command verifies completed manifests and shards before
skipping them. Failed chunks retain their raw files and database. Operational
settings such as worker count, retry count, and storage reserve do not change
the dataset identity, so they can be reduced safely on resume. Cross-filesystem
CLI caching falls back from a hard link to a byte/checksum-verified copy.

The first real Chicago 2019-08-24 pilot produced one authentic sample per lane:

| Lane | Raw compact shard | Canonical materialization |
|---|---:|---:|
| high | 46,176 bytes | 44,570 bytes |
| low | 51,171 bytes | 49,565 bytes |

Both shards passed checksum verification; the transient directory was removed
and an immediate rerun skipped the chunk without network access. The first
seven-day all-site acquisition completed 138 of 140 site-dates in about 3
minutes 43 seconds; two connection-refused failures were recovered by the new
targeted retry. A linear ideal-case extrapolation is about 22 hours, but public
archive load, backoff, and true missing data make **one to three wall days** the
responsible planning range. The observed Chicago raw-plus-SQLite footprint was
about 8.4 MB/site-day; the streaming planner uses 11.5 MB/site-day with
headroom, while the final two-lane tensors use 125 KB/site-day.

Focused and adjacent tests currently pass, including checksum tampering,
materialization, resume identity, storage refusal, exact cleanup ownership,
cross-filesystem copying, targeted retry, definite 404 non-retry, connection
refused/reset retry, SQLite checkpointing, and disappearing-file detection.

### Exact point-backbone commands

No-download plan:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_streaming_core.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --chunk-days 7 \
  --output-root data/streaming-core-v1 \
  --transient-root data/transient/streaming-core-v1 \
  --max-storage-gb 900 --reserve-free-gb 50 \
  --dry-run
```

Build or resume, using conservative public-archive concurrency:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_streaming_core.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --chunk-days 7 \
  --download-workers 2 --archive-workers 4 \
  --retry-incomplete-attempts 3 \
  --retry-download-workers 1 --retry-archive-workers 2 \
  --output-root data/streaming-core-v1 \
  --transient-root data/transient/streaming-core-v1 \
  --max-storage-gb 900 --reserve-free-gb 50
```

Materialize checksum-verified chunks into the exact filenames already consumed
by the trainer, without changing `prepare_all_site_training.py`:

```bash
PYTHONPATH=src .venv/bin/python scripts/materialize_streaming_core.py \
  --manifest data/streaming-core-v1/manifest.json \
  --output-dir artifacts/all-sites-base-v2
```

The V2 missingness-policy output contract is
`{site}_{high|low}_surface_profile_site_v2_dataset.npz`, plus an atomic
materialization manifest with input/output checksums and a masked-window audit.
V1 strict-only derived files are never overwritten during migration.

## Market replay acquisition

The market corpus uses only unauthenticated public `GET` endpoints. The frozen
range is 2021-08-01 through 2026-08-12, with entry at the last complete
one-minute two-sided top-of-book candle ending at or before 02:00 UTC for lows
or 14:00 UTC for highs. Raw microstructure is bounded to six hours before and
two hours after the decision time. Post-decision rows are never eligible for
entry selection.

The 2026-08-13 inventory found 61 historical/current aliases, 40 site/lane
groups, roughly 13,891 finalized lane-dates, and about 80,192 actual bucket
markets. Expect about one quote request per bucket plus a candle and at least
one trade-page request per bucket for microstructure: roughly 240,000 data
requests plus catalog pages. The official Basic read limit is 200 tokens per
second, but latency and retry backoff dominate with the conservative worker
settings, so the expected wall time is many hours. A measured six-bucket event
projected about 0.70 GB final Parquet and 8.2 GB transferred over the full
inventory; busy markets can be several times larger.

Run/resume the fixed-window corpus:

```bash
mkdir -p artifacts/logs
nohup bash scripts/run_kalshi_replay_acquisition.sh \
  > artifacts/logs/kalshi-replay-acquisition.log 2>&1 &
```

Do **not** use `scripts/start_kalshi_full_market_download.sh` for this test. It
captures market-lifetime history that is unnecessary for the frozen entry rule
and has much larger transfer/storage cost.

Kalshi moves older records behind `/historical` according to
`/historical/cutoff`; the downloader queries both catalogs and routes each
request using the current market/trade cutoffs. See the official
[historical-data guide](https://docs.kalshi.com/getting_started/historical_data),
[historical candlestick endpoint](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks),
and [rate-limit table](https://docs.kalshi.com/getting_started/rate_limits).

## Optional internal-disk weather stages

Run each dry run immediately before its real stage. Do not start a later stage
if the reported allowed growth cannot cover its estimate plus overhead.

HRRR snow plan and resumable run:

```bash
PYTHONPATH=src .venv/bin/python scripts/download_hrrr_snow.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --max-storage-gb 900 --reserve-free-gb 50 --dry-run

PYTHONPATH=src .venv/bin/python scripts/download_hrrr_snow.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --download-workers 4 \
  --max-storage-gb 900 --reserve-free-gb 50
```

LAMP plus NDFD plan, isolated from the all-source state identity:

```bash
PYTHONPATH=src .venv/bin/python scripts/backfill_historical.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --source lamp --source ndfd \
  --state-path data/backfill/guidance-only-2019-08-24-2026-08-12.json \
  --max-storage-gb 900 --reserve-free-gb 50 --dry-run

PYTHONPATH=src .venv/bin/python scripts/backfill_historical.py \
  --start-date 2019-08-24 --end-date 2026-08-12 \
  --source lamp --source ndfd \
  --state-path data/backfill/guidance-only-2019-08-24-2026-08-12.json \
  --ndfd-download-workers 2 \
  --max-storage-gb 900 --reserve-free-gb 50
```

Primary public archives are NOAA's
[NBM NODD archive](https://registry.opendata.aws/noaa-nbm/),
[HRRR NODD archive](https://registry.opendata.aws/noaa-hrrr-pds/),
[GOES NODD archive](https://registry.opendata.aws/noaa-goes/), IEM's
[archive](https://mesonet.agron.iastate.edu/archive/), and NOAA's
[LAMP bulletin archive](https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins-year).

## Chronological coverage

Weather-source availability is not rectangular:

| Source/block | Earliest implemented coverage | Important limitation |
|---|---|---|
| BUFKIT/ASOS/CLI backbone | 2019-08-24 tested | Historical archives do not prove original receipt time |
| NBM station text | 2020-05-18 | 01Z/13Z and 00Z/12Z availability use documented proxy rules |
| NBM core/aux base | 2020-09-29 | Older samples have no NBM grid block |
| NDFD AWS | 2020-04-16 | Older data use NCEI WMO archive and product-time proxy |
| NBM aux cloud | 2023-01-17 | Older rows must remain explicitly masked |
| NBM aux hydro | 2026-05-04 | Too new to establish a historical effect |
| HRRR snow | archive supports the full planned range | Uses initialization plus 105 minutes as public-availability proxy |
| GOES | satellite/product era dependent | GOES-16/17, 16/18, and 19/18 routing; archive modification is not receipt |

Kalshi history is even more uneven. High markets for New York and Chicago
begin in August 2021; Austin and Miami begin in May 2023; Denver,
Philadelphia, Los Angeles, and one Houston lineage begin in late 2024 or early
2025; many other high lanes begin only in 2026. Current low histories begin on
2025-12-13 for the oldest lanes and 2026-04-03 for many others. Consequently:

- a weather model can train from 2019, but market profitability cannot be
  evaluated before each lane actually exists;
- there is no honest 40-lane 2021-2024 matrix;
- low-lane strategy selection cannot use a broad pre-2025 history;
- the retrospective 2026 corpus has already been inspected and cannot become
  a pristine holdout by relabeling it.

For leakage control, split by global calendar date across all sites, not by
random row or independent city. Fit feature transforms, weather models,
calibrators, blend weights, thresholds, execution filters, and Kelly policy
only on prior dates. Use lane-specific eligibility masks, retain unavailable
feature blocks as unavailable, and report every fold's site/lane/date coverage.
A genuinely untouched test must be prospective after the entire rule is frozen.

## Remaining validity gaps

- IEM historical BUFKIT and ASOS records establish archive replay, not the
  original wall-clock time at which a live trader could first retrieve them.
  Exact precommitted cycles and observation valid times are enforced, but these
  rows must remain labeled `historical_archive_replay`.
- GOES S3 `Last-Modified` can reflect archive migration. NDFD pre-AWS WMO time,
  HRRR initialization-plus-105-minutes, and several guidance release times are
  explicit availability proxies rather than captured prospective receipts.
- Public Kalshi history reconstructs one-minute top-of-book and public trades,
  but not historical depth, displayed size, queue priority, cancellations, or
  guaranteed large fills. The primary replay should remain one taker contract;
  Kelly-sized histories are capacity counterfactuals.
- The historical supplemental orchestrator couples NBM grids and station text;
  there is not yet a station-text-only full-range command. On this disk,
  selecting `--source nbm` requests the entire 224.146 GB block and must fail
  the storage gate.
- No amount of CPU use repairs missing history. Multi-patch CNN benchmarking
  should begin only after authentic nonempty patch blocks exist; zero-block
  prepared files are not training-ready.

## Completion gate

Data acquisition is complete only when all root/chunk/shard/manifest checksums
verify, all required site-dates are either complete or explicitly classified,
canonical materialization succeeds, market partitions pass fixed-time/no-
post-decision checks, and every experiment fold publishes its chronological
coverage. Profitability then still requires after-cost walk-forward and
prospective evidence; successful downloading or low weather RMSE alone is not
evidence of a tradable edge.
