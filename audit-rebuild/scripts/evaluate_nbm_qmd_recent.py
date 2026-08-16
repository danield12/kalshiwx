#!/usr/bin/env python3
"""Run the bounded Aug 6-12, 2026 NBM QMD point-in-time replay."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

from kalshiwx.nbm_hindcast import load_lane_forecasts, replay


DEFAULT_SITES = ("atlanta", "austin", "boston", "dallas", "dc", "denver")


def dates_between(start: date, end: date) -> list[date]:
    return [start + timedelta(days=index) for index in range((end - start).days + 1)]


def report_markdown(result: dict, *, sites: list[str], start: date, end: date) -> str:
    trading = result["trading"]
    scores = result["forecast_scores"]
    coverage = result["coverage"]
    raw = trading["raw_full_kelly_contracts"]
    raw_range = f"{min(raw)}-{max(raw)}" if raw else "n/a"
    counterfactual = result["research_counterfactual_uncapped_full_kelly"]
    counter_summary = counterfactual["summary"]
    expected_markets = coverage["lane_count"] * 6
    missing_markets = expected_markets - coverage["quoted_market_count"]
    trade_rows = "\n".join(
        "| {target_date} | {decision} | {site} {kind} | `{ticker}` {side} | "
        "{probability:.1%} | ${ask:.2f} | ${risk:.2f} | {kelly} -> 1 | {outcome} | ${pnl:.2f} |".format(
            target_date=trade["target_date"],
            decision=trade["decision_at"][11:16] + "Z",
            site=trade["site"],
            kind=trade["kind"],
            ticker=trade["ticker"],
            side=trade["side"].upper(),
            probability=float(trade["probability"]),
            ask=float(trade["ask"]),
            risk=float(trade["all_in_risk"]),
            kelly=trade["full_kelly_contracts_before_caps"],
            outcome="win" if trade["won"] else "loss",
            pnl=float(trade["net_pnl"]),
        )
        for trade in result["trades"]
    ) or "| _none_ | | | | | | | | | |"
    counter_rows = "\n".join(
        "| {target_date} | ${bankroll:.2f} | ${cash:.2f} | {fraction:.1%} | "
        "{target} | {cash_limit} | {contracts} | ${risk:.2f} | {outcome} | ${pnl:.2f} |".format(
            target_date=signal["target_date"],
            bankroll=float(signal["realized_equity_bankroll"]),
            cash=float(signal["available_cash_before"]),
            fraction=float(signal["full_kelly_fraction"]),
            target=signal["full_kelly_target_contracts"],
            cash_limit=signal["available_cash_contract_limit"],
            contracts=signal["contracts"],
            risk=float(signal["risk_locked"]),
            outcome=("skipped" if not signal["contracts"] else
                     "win" if signal["won"] else "loss"),
            pnl=float(signal["net_pnl"] or 0),
        )
        for signal in counterfactual["signals"]
    )
    return f"""# Bounded NBM QMD point-in-time replay

This is a descriptive seven-day research sample, not evidence of a profitable
strategy and not authorization to trade. Six sites with complete two-lane quote
caches and the latest seven finalized pre-provider-transition dates were fixed
before the replay; no parameter was tuned to these results. Site inclusion was
therefore based on download completeness, not random sampling. One Atlanta
response was inspected while validating the public API schema, so this is not
a pristine holdout. Nothing here is extrapolated beyond the rows below.

## Design

- Dates: {start.isoformat()} through {end.isoformat()} (inclusive).
- Sites: {", ".join(sites)}.
- Complete site/lane/date snapshots: {coverage["lane_count"]} (6 sites x 2 lanes
  x 7 dates); executable quotes for {coverage["quoted_market_count"]} of
  {expected_markets} listed binary markets ({missing_markets} missing).
- Frozen inputs: same-day 01Z NBP for highs and prior-day 13Z NBP for lows.
- Exactly one quote cutoff per lane: 14:00Z highs, 02:00Z lows. The last
  candlestick at or before the cutoff is used; there is no best-snapshot search.
- Shared $20 wallet. Full binary Kelly is computed with multiplier 1.0 after
  $0.01 slippage and at least $0.02 fee. Whole contracts are floored, never
  rounded up, then hard-capped at one contract, $2 open risk, and one trade per
  target date. At 02Z, the replay cannot see the later 14Z lane.

## Results

- Trades: {trading["trade_count"]}; wins/losses: {trading["wins"]}/{trading["losses"]}.
- Net P&L after modeled costs: ${float(trading["net_pnl"]):.2f}; ending wallet:
  ${float(trading["ending_bankroll"]):.2f}.
- Gross P&L at displayed asks: ${float(trading["gross_quote_pnl"]):.2f}; modeled
  slippage: ${float(trading["modeled_slippage"]):.2f}; modeled fees:
  ${float(trading["modeled_fees"]):.2f}.
- Deployed capital: ${float(trading["capital_deployed"]):.2f}; return on deployed
  capital: {100 * float(trading["return_on_deployed_capital"] or 0):.2f}%; bankroll
  return: {100 * float(trading["bankroll_return"]):.2f}%.
- Maximum settled-equity drawdown: ${float(trading["maximum_drawdown_dollars"]):.2f}.
- Raw full-Kelly recommendations were {raw_range} contracts on accepted trades;
  safety-capped contracts actually simulated: {trading["safety_capped_contracts"]}.
- Forecast checks on {coverage["scored_lane_count"]} finalized site/lane outcomes:
  multiclass integer-temperature Brier {float(scores["multiclass_brier_mean"]):.4f},
  median absolute error {float(scores["median_absolute_error_f"]):.1f} F,
  central-50% coverage {100 * float(scores["central_50_coverage"]):.1f}%, and
  central-80% coverage {100 * float(scores["central_80_coverage"]):.1f}%.

## Settled simulated trades

| Date | Cutoff | Market/side | Contract | Model p | Ask | All-in risk | Raw Kelly -> cap | Result | Net P&L |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
{trade_rows}

## Unsafe research-only: literal uncapped full Kelly

This is not the operational policy. It removes the one-contract and $2 open-risk
caps from the same seven already-selected signals. It applies the literal Kelly
multiplier of 1.0, floors to whole contracts, uses no leverage, and limits size
only to available cash. Cash stays locked until each market's actual settlement
timestamp; unresolved capital is not reused. The bankroll used by Kelly is the
same realized-equity policy as the capped replay: $20 plus settled P&L.

- Executed contract sequence: {counter_summary["contracts"]}.
- Executed signals: {counter_summary["executed_signal_count"]}; zero-contract
  cash skip: {counter_summary["zero_contract_signal_count"]}; cash-limited
  signals: {counter_summary["cash_limited_signal_count"]}.
- Total contracts: {counter_summary["total_contracts"]}; recycled capital
  deployed: ${float(counter_summary["capital_deployed"]):.2f}.
- Net P&L: ${float(counter_summary["net_pnl"]):.2f}; ending wallet:
  ${float(counter_summary["ending_wallet"]):.2f}; bankroll return:
  {100 * float(counter_summary["bankroll_return"]):.2f}%.
- Peak realized equity: ${float(counter_summary["peak_realized_equity"]):.2f};
  maximum drawdown: ${float(counter_summary["maximum_drawdown_dollars"]):.2f}
  ({100 * float(counter_summary["maximum_drawdown_from_peak_fraction"]):.1f}% of peak).

| Date | Realized-equity bankroll | Cash before | Kelly fraction | Target contracts | Cash limit | Executed | Risk locked | Result | Net P&L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{counter_rows}

This counterfactual lost the entire $20 wallet. Its large sizes come from
applying full Kelly to uncalibrated tail probabilities; they are evidence of
model-risk amplification, not evidence that the positions were appropriate.

## Limitations

- Seven days is far too small for an edge claim, confidence interval, regime
  analysis, or model selection. The six sites are a convenience sample.
- The raw QMD-to-PMF transform is deliberately uncalibrated. Full Kelly is
  therefore especially fragile because probability error directly magnifies
  size; the one-contract cap dominates every accepted trade in this replay.
- Quote coverage is incomplete within some events: Brier/MAE
  use finalized temperature values, while trading only considers buckets with
  a valid executable snapshot. There is no assumption that a missing quote
  could fill.
- Candlestick closes show displayed executable asks, not queue depth or a
  guaranteed historical fill. A fixed $0.01 adverse slippage buffer is only a
  stress assumption.
- This window predates Kalshi's announced Aug 14, 2026 transition to The Weather
  Company settlement. It does not validate the forward settlement regime.
- The fee is a conservative isolated retail estimate, not an exchange fill
  ledger. Actual account precision and fee accumulation can differ.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/nbm_qmd_recent/raw"))
    parser.add_argument("--quote-root", type=Path, default=Path("data/nbm_qmd_recent/quotes"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/nbm_qmd_recent/result.json"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/nbm_qmd_recent/REPORT.md"))
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 8, 6))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 8, 12))
    parser.add_argument("--site", action="append", choices=DEFAULT_SITES)
    args = parser.parse_args()
    if args.start > args.end:
        raise SystemExit("--start cannot be after --end")
    sites = args.site or list(DEFAULT_SITES)
    target_dates = dates_between(args.start, args.end)
    site_kinds = [(site, kind) for site in sites for kind in ("low", "high")]
    forecasts, nbp_assets = load_lane_forecasts(
        raw_root=args.raw_root,
        target_dates=target_dates,
        site_kinds=site_kinds,
    )
    lanes = []
    omitted = []
    for site, kind in site_kinds:
        path = args.quote_root / f"{site}-{kind}.json"
        if not path.exists():
            omitted.append({"site": site, "kind": kind, "reason": "missing_cache"})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        complete = set(payload.get("completed_dates", []))
        for target in target_dates:
            key = (site, kind, target.isoformat())
            if target.isoformat() not in complete:
                omitted.append({"site": site, "kind": kind, "date": target.isoformat(),
                                "reason": "date_not_completed"})
                continue
            lanes.append((forecasts[key], path))
    result = replay(lanes=lanes)
    result["nbp_assets"] = nbp_assets
    result["omitted_lanes"] = omitted
    result["sample"] = {
        "sites": sites,
        "start_date": args.start.isoformat(),
        "end_date": args.end.isoformat(),
        "selection_note": "bounded convenience sample; no extrapolation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_markdown(result, sites=sites, start=args.start, end=args.end),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(args.report),
                      "coverage": result["coverage"], "trading": result["trading"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
