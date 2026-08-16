# Frozen primary temporal weather protocol

## Status

The trainable corpus is the v4 rebuild of `streaming_core_primary_backfill_v3`
(output root `data/streaming-primary-v4`; label selector policy
`nws_cli_physical_afos_expiration_chain_v8`): exact causal
BUFKIT cycles plus authenticated raw NWS CLI proxy labels. It is not the legacy
`streaming-core-v1` ASOS-era corpus, and it supersedes the
`streaming_core_primary_backfill_v2` acquisition (policy
`bufkit_cli_primary_v2`), which hard-failed on 2026-08-13 at chunk
20191214-20191220 because its `model_cycle_missingness: fail_closed` rule had
no terminal state for a station file verifiably absent from the IEM archive
(seven sites' 2019-12-20 09Z RAP BUFKIT files are missing from an otherwise
present run listing). Policy `bufkit_cli_primary_v3` replaces fail-closed
missingness with verified-absent-cycle lane quarantine; the partial v2 output
under `data/streaming-primary-v2` is retained as history and must not be
resumed or relabeled. The frozen temporal protocol is
`kalshiwx_streaming_temporal_primary_protocol_v6`, SHA-256
`7fd7c41982175fde4685321f1bb4e27736a359f129ecca940f54046503f74a58`
(v6 = selector policy v8: heading-site patterns corrected against the
measured archive vocabulary after strict readiness exposed DC as 100%
falsely absent and Dallas 27% under v7; features, folds, models, and
calibration unchanged; the v3 corpus bulk data was deleted for disk space on 2026-08-15 after
supersession — its root manifest is retained as
`data/streaming-primary-v3-manifest-retained.json` and the corpus is fully
reproducible from the committed v7-selector code).
An import-time guard rejects an unreviewed policy, feature, fold, or model
change. Neither acquisition nor training contains a live-order path.

## Causal source contract

Primary inputs are limited to these precommitted cycles:

| Lane | GFS | RAP | HRRR |
|---|---|---|---|
| high, decision 14Z | 06Z | 09Z | 06Z |
| low, decision 02Z | prior-day 18Z | prior-day 21Z | prior-day 18Z |

HRRR 00Z/12Z is forbidden: sampled IEM archive timestamps were after the
decision cutoff. Each BUFKIT source must use the exact frozen station filename,
and its raw checksum, URL, station number, geometry, initialization, valid
times, leads, and finite core temperature coverage are verified before and
after transient cleanup. GFS and RAP cover every hourly valid time strictly
before the fixed-local-standard settlement end. Archived HRRR is frozen to
F00..F36; only Pacific low has one honest structural missing hour at F37.

When one of a lane's exact precommitted station files is verifiably absent
from the archive — the file is missing from a successfully retrieved run
listing, the run listing is empty, or the run listing itself returns HTTP
404 — that lane is quarantined non-sample for that site-date, exactly parallel
to label quarantine: no cycle substitution, no interpolation, and the other
lane remains usable. Per-cycle absence evidence (listing URL, listing SHA-256
and entry count, or the 404 status) is retained in the chunk manifest,
re-verified by chunk verification, and re-derived from a fresh listing on
every acquisition attempt rather than resumed. A listed file whose freshly
downloaded content fails the structural contract is refetched once after
dropping the cached bytes; only a byte-identical body failing again is
classified `station_file_defective_content` (observed: IEM's archived RAP
files for 2020-02-25 21Z through 2020-02-27 09Z are full-length but contain
zero parseable profiles), with the content hash, byte count, and failure
reason retained as evidence. Transient network failures,
HTTP 5xx, rate limits, and short bodies (verified against Content-Length) are
never classified as absence or defect; they remain
fail-closed retries. This is `model_cycle_missingness:
verified_absent_cycle_lane_quarantine_v1` in policy `bufkit_cli_primary_v3`.

Tensor lengths are exact: high has 24 steps in Eastern/Central, 25 in
Mountain/Phoenix, and 26 in Pacific; low has 36, 37, and 38 respectively. The
timeline never contains the excluded settlement-end endpoint. Availability,
settlement-window, and hours-from-settlement-start masks are verified exactly.

Historical ASOS is absent from acquisition status, features, and readiness.
Those files do not prove original receipt time, so conditioning primary sample
inclusion on their availability would introduce selection bias. A prospective
ASOS challenger must record `ingested_at <= decision_cutoff`, use a separate
identity, and report both full-primary and frozen paired-subset results.

## Label contract

The training target tier is literally `NWS_CLI_proxy` with
`exchange_exact=false`. It must never be described as a verified Kalshi
settlement result.

Raw IEM AFOS ZIPs are requested by exact dated PIL/CCCC and target year, from
January 1 through the following January 15. The latter date is acquisition
margin, not the governing revision cutoff. A cache is accepted only after its
request window has closed; its canonical `fetched_at` must also be at or after
that close. ZIP, index, and provenance bytes remain in the durable cache and
are checksum-verified during every compact-chunk verification.

Every physical ZIP member is indexed by ordinal, local-header offset, name,
CRC, compressed size, byte count, and raw SHA-256. IEM can repeat a filename:
the retained 2019 Austin archive contains two byte-identical physical
`CLIAUS_201902102247.txt` entries. Both remain authenticated in the raw index;
an identical logical product is deduplicated only at the selector boundary,
while both candidates from a same-ID byte conflict remain authenticated and are
ordered by their resolved internal WMO availability. A real Boston pair at the
same 21:48 outer ID carries internal 21:49/21:53 issue clocks. A temperature-
changing governing revision chain still quarantines; physical identity never
licenses outcome-based revision choice.

The pure selector requires the exact site/date heading, a full-day YESTERDAY
report, no `VALID AS OF`, exact integer high/low values, and dated PIL/CCCC.
Each identity freezes the conservative historical contract proxy
`target date + 7 calendar days at 10:00 America/New_York`. The latest stable
qualifying value at or before that cutoff governs; later revisions remain in
the audit but are non-governing. Value-changing or malformed governing chains
and missing lanes are quarantined. Quarantine is per `(site,date,kind)`; the
other lane remains usable. Compact verification reopens raw products, reruns
the selector, and requires exact equality with stored provenance.

Every numeric row carries canonical UTC `label_available_at`. A fit may use it
only when `label_available_at` is no later than the first evaluation/application
decision cutoff, and an additional one-target-date embargo applies. The same
gate covers lane fits, stack weights, and PMF calibration.

Because the annual cache must be complete, the current corpus identity can
evaluate at most 2019-08-24 through 2025-12-31. A 2026 corpus requires a
separately versioned completed per-target acquisition; an annual 2026 request
cannot be authenticated before 2027-01-15.

## Frozen model and chronology

All models predict residual temperature from the three-model daily-extreme
mean baseline. Each lane has a fixed XGBoost summary model; high and low each
have a pooled temporal CNN with site embedding and explicit finite/timestep
masks. Missing values are never interpolated. XGBoost uses native UBJ and Torch
states are numeric NPZ, both with source/cache/protocol checksums.

| Fold | Training cutoff | Predictions | Role |
|---|---|---|---|
| fold-2022 | 2021-12-31 | 2022 | stack fit only |
| fold-2023 | 2022-12-31 | 2023 | PMF calibration only |
| fold-2024 | 2023-12-31 | 2024 | frozen weather/PMF validation |
| fold-2025plus | 2024-12-31 | 2025+ | historical evaluation, not blind |

The stack is nonnegative and sums to one. The PMF is a per-lane Gaussian on an
integer -80F..150F grid, with 2023 residual bias and standard deviation and a
fixed 1F sigma floor. Nothing may select hyperparameters, transforms,
calibration, market thresholds, or Kelly sizing from 2024+ outcomes.

## Commands

Plan without network access:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_streaming_primary.py \
  --start-date 2019-08-24 --end-date 2025-12-31 \
  --output-root data/streaming-primary-v4 \
  --transient-root data/transient/streaming-primary-v3 \
  --chunk-days 7 --download-workers 2 --archive-workers 4 \
  --reserve-free-gb 50 --dry-run
```

The same command without `--dry-run` builds or checksum-resumes. Materialize
only verified chunks:

```bash
PYTHONPATH=src .venv/bin/python scripts/materialize_streaming_primary.py \
  --streaming-manifest data/streaming-primary-v4/manifest.json \
  --output-dir artifacts/streaming-primary-v4

PYTHONPATH=src .venv/bin/python scripts/check_streaming_temporal_readiness.py \
  --materialization-manifest \
  artifacts/streaming-primary-v4/streaming-primary-materialization-manifest.json
```

Strict readiness requires the exact complete planned chunk set, 40 canonical
lanes, current-byte checksums, canonical policy/tier fields, structural masks,
and per-fold minimums (500 fit rows, 300 evaluation rows; 180 for 2025plus).
Partial smoke is explicitly non-evaluative and never fits a model:

```bash
PYTHONPATH=src .venv/bin/python scripts/materialize_streaming_primary.py \
  --streaming-manifest data/streaming-primary-v4/manifest.json \
  --output-dir artifacts/streaming-primary-v4-partial --allow-partial

PYTHONPATH=src .venv/bin/python scripts/check_streaming_temporal_readiness.py \
  --materialization-manifest \
  artifacts/streaming-primary-v4-partial/streaming-primary-materialization-manifest.json \
  --output artifacts/streaming-primary-v4-smoke/readiness.json --partial-smoke

PYTHONPATH=src .venv/bin/python scripts/smoke_streaming_temporal.py
```

After strict readiness alone:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_streaming_temporal.py \
  --materialization-manifest \
  artifacts/streaming-primary-v4/streaming-primary-materialization-manifest.json \
  --output-dir artifacts/streaming-primary-temporal-v5 \
  --cache-dir artifacts/streaming-primary-temporal-v5/cache \
  --xgboost-threads 10 --torch-threads 8
```

Legacy `materialize_streaming_core.py`, `all-sites-base-v1/v2`, and old ASOS
cache commands are superseded for this primary experiment and are not valid
training inputs.
