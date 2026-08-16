# Primary CPU training execution plan

This is the bounded execution order for the BUFKIT + authenticated raw-CLI
proxy experiment. It does not authorize live orders.

## Host limits

The host has 10 CPU cores, 16 GB RAM, and about 67 GiB currently free. The
50 GB reserve leaves roughly 17 GiB for new data. The 2019-08-24 through
2025-12-31 primary range has 2,322 dates and 46,440 site-dates. At the measured
planning rate, compact two-lane shards are about 5.8 GB total. A seven-day
all-site transient chunk is bounded near 1.61 GB; only one weather compiler may
run at a time. Durable raw AFOS cache, manifests, materializations, and model
artifacts add overhead, so the storage guard is mandatory at every chunk.

The 400+ GB spatial/NBM/GOES theory remains infeasible on this internal disk.
This plan tests the causal point-profile theory only.

## Execution gates

1. Run the full repository tests. Do not acquire if any test fails.
2. Run the one-day 20-site authentic pilot with `--max-chunks 1` into a distinct
   pilot root. Verify raw AFOS replay, exact model sources, sparse quarantine,
   40 lane accounting, transient cleanup, and checksum-only resume.
3. Materialize the pilot with `--allow-partial`; run partial readiness and smoke.
   It must remain `training_ready=false` and `model_fitted=false`.
4. Start one full compiler at two site/date download workers and four archive
   workers. Resume only at verified chunk boundaries; never run a competing
   weather download process.
5. Materialize the complete source and run strict readiness. Stop unless
   `ready=true`.
6. Train the frozen temporal protocol with 10 XGBoost and 8 Torch threads. No
   hyperparameter search is authorized.
7. Compare weather probabilities to separately authenticated market snapshots
   and exchange outcomes. The NWS target is a proxy, not exchange-exact P&L.

## Exact commands

No-download identity/storage plan:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_streaming_primary.py \
  --start-date 2019-08-24 --end-date 2025-12-31 \
  --output-root data/streaming-primary-v3 \
  --transient-root data/transient/streaming-primary-v3 \
  --chunk-days 7 --download-workers 2 --archive-workers 4 \
  --max-storage-gb 900 --reserve-free-gb 50 --dry-run
```

Authentic bounded pilot (network, no orders):

```bash
PYTHONPATH=src .venv/bin/python scripts/build_streaming_primary.py \
  --start-date 2019-08-24 --end-date 2019-08-24 \
  --output-root data/streaming-primary-v2-pilot-afos-v6 \
  --transient-root data/transient/streaming-primary-v2-pilot-afos-v6 \
  --chunk-days 1 --max-chunks 1 \
  --download-workers 2 --archive-workers 4 \
  --max-storage-gb 900 --reserve-free-gb 50
```

The older `data/streaming-primary-v2-pilot` and
`data/streaming-primary-v2-pilot-afos-v5` are intentionally retained failed
attempts. Do not relabel, overwrite, or resume either under the v6 physical
ZIP-revision identity.

Full build/resume is the first command without `--dry-run`. Then:

```bash
PYTHONPATH=src .venv/bin/python scripts/materialize_streaming_primary.py \
  --streaming-manifest data/streaming-primary-v3/manifest.json \
  --output-dir artifacts/streaming-primary-v3

PYTHONPATH=src .venv/bin/python scripts/check_streaming_temporal_readiness.py

PYTHONPATH=src .venv/bin/python scripts/train_streaming_temporal.py \
  --materialization-manifest \
  artifacts/streaming-primary-v3/streaming-primary-materialization-manifest.json \
  --output-dir artifacts/streaming-primary-temporal-v5 \
  --cache-dir artifacts/streaming-primary-temporal-v5/cache \
  --xgboost-threads 10 --torch-threads 8
```

Record chunk wall time, bytes, retries, source failures, peak RSS, training
wall time, and samples/second. A completed model is still only a research
artifact: profitability requires held-out exchange outcomes, point-in-time
quotes, fees, slippage, liquidity, cash locking, and an independently frozen
sizing policy. Full Kelly is not justified by this experiment.
