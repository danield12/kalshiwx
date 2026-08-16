# Kalshi historical market replay protocol

## Frozen scope

The acquisition experiment is `weather-replay-through-2026-08-12`. It queries
only Kalshi's unauthenticated public `GET` endpoints and submits no orders. The
requested range is 2021-08-01 through 2026-08-12, but each lane contains only
the dates on which its registered high- or low-temperature series actually
existed and finalized.

Settlement truth is archived independently from decision quotes. The quote
collector intentionally retains only markets with an executable pre-cutoff
quote, so it cannot prove that an event definition is complete or authenticate
an exact temperature. `scripts/download_kalshi_settlement_archive.py` paginates
both public market partitions for every registered temperature-series alias,
retains exact response bytes/URLs/cursors/checksums, fails on cross-partition
differences, and validates complete finalized bucket events. A lane-date is
called `kalshi_finalized_expiration_value` and `exchange_exact=true` only when
every associated event exposes the same finite integer expiration value and all
bucket results agree. Missing values remain usable for finalized P&L but are
not silently replaced by an NWS proxy.

The cutoff is deliberately earlier than the first future/prospective
experiment. Historical results through this date have already been inspected,
so they are a chronological retrospective diagnostic, not a pristine new
holdout. A genuine untouched test must start after the model, calibrator, and
trading rule are frozen.

## Fixed replay timestamps

| Lane | Decision timestamp | Quote selection |
|---|---:|---|
| Daily low | 02:00:00 UTC on the target date | Last complete one-minute two-sided top-of-book candle ending at or before 02:00 UTC |
| Daily high | 14:00:00 UTC on the target date | Last complete one-minute two-sided top-of-book candle ending at or before 14:00 UTC |

There is no best-hour or best-snapshot search. The quote cache requests only the
hour ending at the fixed decision time. The raw market archive preserves six
hours before and two hours after that time; preparation discards all
post-decision rows when constructing the entry snapshot. A strict final replay
should use `--microstructure-fallback error` and, for its primary execution
sensitivity, `--max-quote-age-seconds 60`. Wider predeclared quote-age and
spread thresholds are sensitivity analyses, not substitutes for the primary
result.

## What the public API can and cannot reconstruct

Kalshi partitions data at `/historical/cutoff`. At the 2026-08-13 audit, the
market-settlement and public-trade cutoffs were both 2026-06-14T00:00:00Z.
Markets, candlesticks, and trades before their relevant moving cutoffs must be
read from `/historical/...`; newer records must be read from the live endpoints.
The downloader queries both catalogs, routes each data request by the current
cutoff, paginates public trades, and deduplicates by ticker or trade ID.

The public history provides finalized market definitions and results,
one-minute YES bid/ask and trade-price OHLC candles, volume, open interest, and
timestamped public trades. It does **not** provide historical order-book depth,
displayed size at each old quote, maker queue position, order cancellations, or
enough information to guarantee a large historical fill. The primary replay is
therefore one taker contract at the displayed ask plus a declared slippage
allowance. Larger Kelly sizes are mathematical counterfactuals, not executable
capacity claims. Prospective depth must be captured from authenticated
WebSocket order-book snapshots and deltas.

Series fee metadata is frozen separately, including historical scheduled
changes. The sampled weather series all reported `quadratic`, multiplier 1,
and no historical changes. A retail one-order replay rounds the aggregate fee
conservatively to a cent; exchange-reported fees remain authoritative for any
future real fill.

## Observed historical coverage

Coverage is structurally uneven, which prevents pretending that every one of
the 40 lanes has a 2021 history:

- Chicago and New York high markets begin in August 2021.
- Austin and Miami highs begin in May 2023.
- Denver, Philadelphia, Los Angeles, and a retired Houston-high series begin in
  late 2024 or early 2025.
- Most newly added high markets begin from January or February 2026.
- The oldest current low lanes begin 2025-12-13; most additional lows begin
  2026-04-03.

After removing the two still-open August 13–14 event dates from the catalog
counts, the audit expects about 13,898 distinct supported lane-dates and roughly
83,388 bucket markets through 2026-08-12. Each normal temperature event has six
mutually exclusive buckets. Exact per-lane dates are written into the quote and
raw manifests rather than inferred from a rectangular calendar.

## Storage and request estimate

The machine had about 68 GiB free before acquisition. A measured six-bucket
Atlanta high event produced 1,103 candle rows, 651 public trades, and 49,992
bytes of checksum-verified Parquet for the fixed eight-hour archive. Its raw API
JSON was about 0.59 MB. Linear extrapolation is about 0.70 GB of Parquet and
8.2 GB transferred for all known lane-dates; allowing several-fold variation
for busy markets still fits beneath the pipeline's 50 GB free-space reserve.
Full open-to-close histories are intentionally excluded from this acquisition
because they are unnecessary for the fixed-entry test and have materially
higher transfer and storage cost.

The full job requires approximately one quote-candle request plus one raw
candle request and one paginated-trade request per bucket, in addition to
catalog pages. API latency and rate limits, not CPU, dominate; completion may
take many hours. Six market workers and two target-date workers keep each stage
bounded at approximately twelve concurrent data requests. HTTP 429, transient
network failures, and 5xx responses use exponential retry.

## Run and resume

```bash
mkdir -p artifacts/logs

nohup bash scripts/run_kalshi_replay_acquisition.sh \
  > artifacts/logs/kalshi-replay-acquisition.log 2>&1 &
```

Rerunning the same command resumes from atomic quote checkpoints and immutable
per-date Parquet partitions. The pipeline then downloads fee history, prepares
decision-time execution indexes, verifies every partition checksum, checks that
no quote is post-decision, requires exact quote/index price and timestamp
agreement, and writes `data/kalshi/replay-corpus-manifest.json` with a frozen
corpus identity hash.

The resulting artifacts are not sufficient by themselves to validate the
weather model. They must be joined only to point-in-time forecasts whose issue,
availability, and ingestion timestamps precede the corresponding 02Z/14Z
decision cutoff, and to finalized exchange outcomes audited against the
provider-versioned official temperature labels.

## Frozen profitability evaluator

The consumer contract is implemented in
`src/kalshiwx/market_replay_evaluator.py` and has immutable identity
`kalshiwx_market_microstructure_evaluator_v1`. Its canonical contract SHA-256
is emitted by `scripts/evaluate_market_replay.py --write-contract-only`; a
change to the rule changes that identity and requires a new experiment.

The evaluator preserves the friend's proposed **NO-only** thesis. It selects at
most one highest contemporaneous after-cost NO edge per complete event. The
minimum net-edge thresholds are predeclared at 2c, 5c, and 8c; adverse
slippage stresses are 0c, 1c, 3c, 5c, and 7c. The primary scenario is a 2c
threshold and 1c slippage. All 15 cells are reported, and no outcome is read to
choose a threshold, side, timestamp, or slippage allowance.

A forecast input is an immutable point-in-time temperature PMF. Its model-fit
cutoff and every source-evidence cutoff must independently precede forecast
production; forecast availability must precede the fixed decision. The
evaluator does not assume a false total ordering between, for example, an older
NWP issue and a newer but still cutoff-safe ASOS observation. The PMF producer
must retain per-asset issue, availability, ingestion, byte-count, and checksum
provenance.

Every admitted lane/date must have exactly six unique finalized bucket markets
that partition the PMF support once, contract probabilities summing to one,
and exactly one YES settlement. All six contracts must have exact timestamp and
ask agreement between the quote cache and checksum-verified prepared execution
index. A one-minute candle's `end_period_ts` is treated as its observable bar
close; it must be no later than the decision. The primary accepts only bars
ending 0--60 seconds before the cutoff. There is no quote-cache fallback.

Fees are resolved from the series schedule effective at decision time. If a
decision predates the earliest recorded historical change, the event fails
closed because current metadata cannot prove the older schedule. A series with
no returned historical changes is explicitly labeled as relying on the API's
empty change history.

One displayed taker contract is the executable primary result. Entry cash is
unavailable until the exchange settlement timestamp. The parallel unscaled
isolated-signal full-Kelly result has the same cash locks and no leverage, but
is a capacity counterfactual only: public history contains no depth, queue, or
large-fill evidence, and it is not joint portfolio Kelly.

The final command intentionally refuses to score an absent or invalid frozen
corpus:

```bash
PYTHONPATH=src ./.venv/bin/python scripts/evaluate_market_replay.py \
  --pmf-artifact artifacts/frozen-point-in-time-pmfs.json \
  --corpus-manifest data/kalshi/replay-corpus-manifest.json \
  --output artifacts/market-replay-evaluator/result.json
```

Partial acquisition or fixtures may exercise the contract in tests, but must
be labeled `partial_contract_smoke_non_evaluative`; they cannot be cited as
strategy performance.
