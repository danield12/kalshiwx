# Paper-only forward test

`kalshiwx-paper` is a deliberately offline execution boundary. It reads
normalized quote/model records from disk or stdin and writes an immutable
SQLite event log. It contains no HTTP client, credential handling, Kalshi
`POST`, or live-order submission code.

This is a measurement tool, not evidence that the strategy is profitable.
Keep it in paper mode until a long prospective sample covers different cities,
seasons, and forecast regimes and remains positive after all recorded costs.

## Safety defaults

- starting capital cannot exceed **$20** unless a different ceiling is supplied
  in an explicit, immutable risk configuration at ledger creation;
- one simulated contract per Kalshi market, ever;
- one accepted event per target date; the scanner ranks same-snapshot
  candidates by modeled net edge before the ledger evaluates them;
- at most **$2** of total open cost basis;
- stop new entries after **$1** of realized loss on a UTC day;
- stop new entries at **$2** realized peak-to-current drawdown;
- require at least **$0.08** expected profit per contract after the selected-side
  ask, fixed slippage, and estimated fee;
- record raw **full Kelly** as a diagnostic, but never deploy from an
  uncalibrated point estimate;
- deploy the maximum uncertainty-adjusted Kelly justified by a fixed policy:
  one-sided 95% Wilson lower bound from at least 100 strictly prior,
  independent resolved target dates spanning at least 60 calendar days, then
  full Kelly at that lower-bound probability; missing, stale, mismatched, or
  insufficient evidence makes deployable Kelly exactly zero;
- whole-contract sizing rounds down, then the one-contract and $2 wallet caps
  apply; no fractional-Kelly multiplier is fitted to a backtest;
- when deployable Kelly is zero, optionally record at most one virtual
  research sample per target date in a separate no-cash ledger stream; this is
  calibration data collection, not a paper-wallet fill or order;
- use the greater of a supplied fee, a quadratic fee estimate, and the default
  conservative **$0.02** fee floor;
- use the greater of the policy's **$0.01** slippage and a record's optional
  `slippage_buffer`.

The daily stop is based on settlement timestamps. The drawdown is based on
realized settlements and does not reset. Open positions are also bounded by the
separate $2 cost-at-risk limit. Status reports equity before marking open
positions because this offline ledger has no trustworthy live mark source.

## Candidate format

Input may be JSON, JSONL, or CSV. Each row is one selected-side candidate:

```json
{
  "observed_at": "2026-08-13T14:00:00Z",
  "target_date": "2026-08-13",
  "event_ticker": "KXHIGHTATL-26AUG13",
  "ticker": "KXHIGHTATL-26AUG13-T90",
  "side": "yes",
  "ask_price": "0.30",
  "model_probability": "0.80",
  "calibration_evidence": {
    "schema_version": "prequential_binomial_calibration_v1",
    "model_version": "nbm-quantiles-v1",
    "as_of": "2026-08-12T23:59:00Z",
    "window_start": "2026-05-01T00:00:00Z",
    "window_end": "2026-08-12T23:00:00Z",
    "source_sha256": "<sha256 of the frozen calibration rows>",
    "unit": "independent_target_date",
    "sample_size": 100,
    "positive_count": 80,
    "probability_bin_lower": "0.75",
    "probability_bin_upper": "0.85"
  },
  "fee_dollars": "0.0149",
  "slippage_buffer": "0.01",
  "quote_source": "kalshi_public_api",
  "model_id": "nbm-quantiles-v1"
}
```

Required fields are a timezone-aware `observed_at`, `ticker` (or
`market_ticker`), `side`, selected-side `ask_price` (or `ask`), and
selected-side `model_probability`. `model_yes_probability` may instead be used;
the ledger converts it for a NO candidate. Decimal strings are recommended.
Unknown fields are retained verbatim in both quote and model snapshots.

Net edge is computed conservatively for one contract as:

```text
selected-side model probability - (ask + slippage + fee)
```

The ledger records both the raw point-estimate Kelly diagnostic and robust
Kelly computed from frozen calibration evidence, including its source hash,
window, sample size, confidence bound, target dollars, pre-cap contracts, and
post-cap contracts. Each ledger is schema v2; schema-v1 ledgers fail closed and
must not be continued under the new policy.

## Commands

From an installed checkout:

```bash
kalshiwx-paper init --ledger data/paper.sqlite --capital 20
kalshiwx-paper ingest --ledger data/paper.sqlite --input candidates.jsonl
kalshiwx-paper status --ledger data/paper.sqlite
kalshiwx-paper report --ledger data/paper.sqlite
kalshiwx-paper settle --ledger data/paper.sqlite \
  --ticker KXHIGHTATL-26AUG13-T90 --outcome yes \
  --at 2026-08-13T23:00:00Z
kalshiwx-paper events --ledger data/paper.sqlite --limit 20
```

From a source checkout, the equivalent entry point is:

```bash
PYTHONPATH=src python3 scripts/paper_trade.py --help
```

The continuous read-only runner scans once in each fixed 02Z/14Z window,
settles paper fills from Kalshi's public finalized result, and polls the public
TWC label source. It has no authenticated client or order-submission code:

```bash
PYTHONPATH=src python3 scripts/run_paper_bot.py \
  --ledger data/paper/prospective-robust-kelly.sqlite --data-dir data/paper --daemon
```

It holds a single-process lock, writes an append-only runner log, and records a
lane as complete after the first error-free snapshot. Restarting it cannot
select a later, more favorable quote in the same entry window.

`init` stores starting capital and every risk setting in the first event.
`ingest` atomically appends quote snapshot, model snapshot, decision, and (only
when accepted) deterministic simulated fill. The fill assumption is immediate
taker execution at selected-side ask plus the conservative slippage buffer.
`settle` appends the manual YES/NO outcome and never edits the fill. SQLite
triggers reject `UPDATE` and `DELETE` against the event table.

To raise the default capital ceiling for a separate experiment, make the choice
explicit and auditable in a JSON file, then pass `--risk-config` only while
creating a new ledger:

```json
{
  "max_starting_capital": "25.00"
}
```

Unspecified settings retain their safe defaults. Risk settings cannot be
changed in an existing ledger.
