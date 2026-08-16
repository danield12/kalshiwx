# Strategy audit and deployment status

## Bottom line

The friend's weather-market thesis is plausible, but the supplied bots do not
contain credible evidence of a profitable strategy. The strongest historical
claims are invalidated by a combination of synthetic prices, full-sample
weather models, retrospective selection of the best hourly snapshot, strategy
selection on the reported period, broken portfolio accounting, and a paper
simulator that fills every order immediately and loses state on restart.

That is enough to call the claimed edge **unproven and the headline backtests
invalid**. It is not enough to conclude that the author intentionally committed
fraud.

No live order was placed during this audit. The authenticated read-only account
check on 2026-08-13 found $19.61 cash, no positions, no resting orders, and no
weather fills in the prior 30 days.

A separate leakage-controlled replay of the repaired NOAA NBM baseline also
failed. Across 84 finalized site/lane outcomes from 2026-08-06 through
2026-08-12, fixed 02Z/14Z quotes produced seven safety-capped trades: one win,
six losses, and **-$1.78** after modeled costs on a shared $20 wallet. Raw full
Kelly requested 23--53 contracts per accepted signal, demonstrating severe
probability overconfidence rather than a validated edge. See the
[bounded replay report](artifacts/nbm_qmd_recent/REPORT.md) and its
[checksummed result](artifacts/nbm_qmd_recent/result.json).

For clarity, a second research-only counterfactual actually executed those
literal full-Kelly sizes subject only to whole contracts, available cash, and
no leverage. Settlement-time cash locks were preserved. Six of seven signals
could execute, totaling 172 contracts; the wallet ended at **$0.00 (-100%)**.
That unsafe counterfactual is reported separately from the operational capped
paper policy.

The legacy headline is now directly reproducible as a lookahead artifact. On
the saved 34-day test window, the promoted rule finds 2,100 NO contracts. If
each contract is assigned the **best future edge anywhere in its complete
48-hour price path**, the replay exactly reproduces **+$446.01**. With the same
model probabilities, eligible tickers, outcomes, fee treatment, and one
contract per ticker, an online implementation that commits at the **first**
2-cent edge crossing loses **-$70.17**. Both variants have 1,592 wins and 508
losses. The $516.18 P&L swing comes from retrospectively replacing entries
with cheaper future prices, not additional forecast skill. The immutable
comparison is in
the [entry-lookahead report](artifacts/legacy_entry_lookahead/REPORT.md) and its
[machine-readable result](artifacts/legacy_entry_lookahead/result.json).

The available legacy data has also now been retrained without the saved
full-sample weather outputs. Twenty-two expanding chronological folds use a
one-target-date outcome embargo and strictly prior calibration. At fixed
02Z/14Z decisions, the resulting coherent six-bucket model is worse than the
normalized market midpoint: event log loss 1.2414 versus 1.1700, event Brier
0.6483 versus 0.6111, and top-bucket accuracy 43.8% versus 49.4%. It beats the
market log loss on only 7 of 22 dates.

The corresponding fixed-time economic replay requires one shared complete
six-contract snapshot and normalized probabilities. Every predeclared
threshold/slippage cell loses money. With a $1,000 wallet, one-contract,
zero-slippage P&L is **-$18.66** at 2c minimum edge, **-$12.08** at 5c, and
**-$7.14** at 8c. On a $19.61 wallet, the unscaled per-signal full-Kelly
counterfactual loses 96.99%--99.85% across the complete matrix; the 2c,
zero-slippage path ends at $0.46. See the
[strict training report](artifacts/legacy_chronological/TRAINING_REPORT.md) and
[authoritative replay report](artifacts/legacy_chronological/REPLAY_REPORT.md).

A second fixed 02Z/14Z decision-time replay is more conservative and includes
actual settlement-time cash locks. Even the leaked full-sample probabilities
lose **-$36.91** over 569 one-contract event selections from a $1,000 research
wallet before any slippage; literal full Kelly loses the entire wallet. On the
actual $19.61 account scale, fixed-time full Kelly exhausts effectively all
cash in five losing entries. These are research diagnostics, not live fills.

## Concrete evidence

- One saved equity series rose from about $15,300 to $51,429 while its reported
  daily P&L summed to only about $298. The approximately $35,837 difference is
  an accounting artifact, not trading profit.
- The promoted research code chose the highest modeled edge across all hourly
  snapshots of each ticker after the fact. Replacing that operation with the
  first observable threshold crossing changes its saved test from roughly
  +$446 to -$70 while holding the 2,100 tickers and outcomes fixed.
- Historical predictions were made with production models trained on the full
  weather sample, including dates being evaluated.
- The standard backtest generated synthetic prices from model probabilities;
  it did not test executable historical asks.
- The nominal “real” backtest reset drawdown state per city/day and used an
  invented spread when executable history was absent.
- The forecast target used the maximum/minimum of two instantaneous GEFS
  temperatures rather than the complete local-calendar daily extreme that
  settles the market.
- Existing paper logs contain no settlement events, reset across restarts, and
  do not show a continuous positive P&L record.
- The repaired fixed-time public-data replay was negative after costs even
  though the median temperature error was only 1 F. Accurate point forecasts
  did not imply calibrated tail probabilities or profitable trades.

## Live-code defects that made the legacy runner unsafe

- Bare `python main.py` resolved to live mode despite documentation calling it
  paper mode.
- Portfolio value omitted cash, so equity and drawdown could begin at zero.
- Settlement P&L read removed API fields, recording losses as zero and wins as
  gross revenue.
- Resting GTC orders were not tracked, deduplicated, expired, or cancelled, so
  the same order could be submitted every loop.
- Shutdown and a purported dry-run liquidation script could cancel unrelated
  manual account orders.
- Current fractional positions were truncated, several current weather ticker
  aliases were omitted, and per-fill fee rounding used an obsolete rule.
- Default risk settings allowed effectively the entire account to be lost.

The legacy runner remains quarantined and should not be started. Its credential
files were changed from mode `0644` to owner-only `0600` without reading or
changing their contents.

## What this repaired build does

The new path is deliberately paper-only:

1. Current U.S. temperature series are identified from a reviewed exact ticker
   registry. Titles and high/low direction must agree; unknown migrations fail
   closed.
2. NOAA NBM probabilistic temperature percentiles are converted into a
   deterministic integer-temperature PMF. The raw bulletin checksum, cycle,
   public-availability time, and local receipt time are recorded. This is an
   uncalibrated shadow baseline, not the missing CNN artifact.
3. Quotes are accepted only in the first ten minutes after the frozen 02Z low
   or 14Z high decision time. The process cannot select a better later snapshot.
4. The offline SQLite ledger is append-only and stores every quote, model
   snapshot, rejection, paper fill, research sample, and final settlement.
5. Kalshi public finalized results settle paper positions. No authenticated
   client, `POST`, or order-submission operation exists in this path.
6. On and after 2026-08-14, The Weather Company's public Kalshi response is
   archived verbatim. Only the first locally observed `official` value becomes
   a label; preliminary values never do. Exact `expiration_value` is compared,
   not only the winning bucket.

Raw full Kelly is retained as a diagnostic without a fractional multiplier:

```text
c = ask + slippage + conservative fee
f* = max(0, (model_probability - c) / (1 - c))
contracts = floor(realized_equity * f* / c)
```

Whole-contract and wallet constraints apply after that target: at most one
contract, one accepted event per target date, $2 total open risk, a $1 daily
realized stop, and a $2 permanent drawdown stop. If full Kelly supports less
than one contract, the engine skips instead of rounding up.

The maximum *deployable* Kelly fraction now uses full Kelly at a precommitted
one-sided 95% Wilson lower confidence bound, not at the raw model probability.
It is zero unless matching, strictly prior calibration evidence contains at
least 100 independent resolved target dates spanning 60 days. Until that gate
passes, the runner can record one clearly labeled virtual research sample per
target date with no cash effect and no live-order capability.

## Evidence required before any live canary

Do not infer profitability from code quality or a handful of wins. Freeze this
rule and require all of the following prospectively:

- at least 100 resolved paper bets and at least 60 calendar days;
- positive after-cost P&L on the single shared $20 ledger;
- a bootstrap interval for mean daily P&L that is not dominated by a few days;
- model Brier/log score better than the normalized market baseline;
- positive closing-line value using recorded executable quotes;
- no dependence on one city, one lane, one month, or tail buckets;
- no settlement-source, timing, checksum, or data-completeness exceptions.

Even if those gates pass, the first live step should be a separately reviewed,
explicitly write-enabled one-contract canary. Nothing in this repository
promises a profit.

## Primary API references

- [Kalshi balance semantics](https://docs.kalshi.com/api-reference/portfolio/get-balance)
- [Kalshi fixed-point migration](https://docs.kalshi.com/getting_started/fixed_point_migration)
- [Kalshi fee rounding](https://docs.kalshi.com/getting_started/fee_rounding)
- [NOAA NBM text products](https://vlab.noaa.gov/web/mdl/nbm-text-products)
- [NOAA NBM probabilistic text card](https://vlab.noaa.gov/web/mdl/nbm-textcard-v4.2)
