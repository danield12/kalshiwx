#!/usr/bin/env python3
"""Stress test the completed-blend confidence penalty and plot profitability."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from kalshiwx.profitability import order_fee


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=Path(
            "artifacts/experiments/completed-pooled-blend-v1/"
            "market-divergence/purchase_comparison.csv"
        ),
    )
    parser.add_argument(
        "--trade-csv",
        type=Path,
        default=Path(
            "artifacts/experiments/completed-pooled-blend-v1/"
            "current-blend/all-fresh-quotes-trades.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/experiments/completed-pooled-blend-v1/"
            "strong-penalty-stress-test"
        ),
    )
    parser.add_argument("--penalty", type=float, default=1.5)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, quoting=csv.QUOTE_MINIMAL)
    os.replace(temporary, path)


def load_rows(args: argparse.Namespace) -> pd.DataFrame:
    comparison = pd.read_csv(args.comparison_csv)
    trades = pd.read_csv(args.trade_csv)
    keys = ["date", "site", "kind", "ticker"]
    fields = keys + [
        "fee_mode", "fixed_fee_per_contract", "fee_rate",
        "slippage_per_contract",
    ]
    frame = comparison.merge(
        trades[fields], on=keys, how="inner", validate="one_to_one",
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["won"] = frame["outcome"].astype(str).str.lower().eq("true")
    return frame.sort_values(keys).reset_index(drop=True)


def economics(
    frame: pd.DataFrame,
    *,
    slippage: float,
    fee_multiplier: float,
) -> pd.DataFrame:
    output = frame.copy()
    requested_execution = output["price"].to_numpy(float) + slippage
    invalid = requested_execution > 1.0
    execution = np.minimum(requested_execution, 1.0)
    fees = np.asarray([
        order_fee(
            float(price),
            1,
            str(row.fee_mode),
            fixed_per_contract=float(row.fixed_fee_per_contract),
            rate=float(row.fee_rate) * fee_multiplier,
        )
        for price, row in zip(execution, output.itertuples(), strict=True)
    ])
    output["stress_execution_price"] = execution
    output["stress_price_capped_at_one"] = invalid
    output["stress_fee"] = fees
    output["stress_slippage"] = slippage
    output["stress_capital"] = execution + fees
    output["stress_pnl"] = output["won"].astype(float) - output["stress_capital"]
    return output


def select_penalty(
    frame: pd.DataFrame,
    penalty: float,
    *,
    edge_retention: float = 1.0,
    cost_column: str = "capital_deployed",
) -> pd.DataFrame:
    probability = (
        frame["market_probability"]
        + edge_retention
        * (frame["component_probability_mean"] - frame["market_probability"])
    )
    conservative = probability - penalty * frame["component_probability_std"]
    return frame.loc[conservative > frame[cost_column]].copy()


def max_drawdown(values: pd.Series) -> float:
    cumulative = values.cumsum()
    return float((cumulative.cummax() - cumulative).max()) if len(values) else 0.0


def summarize(frame: pd.DataFrame, *, stress: bool = False) -> dict:
    capital_column = "stress_capital" if stress else "capital_deployed"
    pnl_column = "stress_pnl" if stress else "pnl"
    fee_column = "stress_fee" if stress else "fee"
    slippage_column = "stress_slippage" if stress else "slippage_per_contract"
    capital = frame[capital_column].astype(float)
    pnl = frame[pnl_column].astype(float)
    positive = pnl[pnl > 0]
    negative = pnl[pnl < 0]
    result = {
        "trades": int(len(frame)),
        "wins": int(frame["won"].sum()),
        "losses": int((~frame["won"]).sum()),
        "win_rate": float(frame["won"].mean()) if len(frame) else None,
        "contract_ask_cost_dollars": float(frame["price"].sum()),
        "slippage_cost_dollars": float(frame[slippage_column].sum()),
        "fee_cost_dollars": float(frame[fee_column].sum()),
        "money_deployed_dollars": float(capital.sum()),
        "gross_payout_received_dollars": float(frame["won"].sum()),
        "profit_from_winning_trades_dollars": float(positive.sum()),
        "money_lost_on_losing_trades_dollars": float(-negative.sum()),
        "net_profit_dollars": float(pnl.sum()),
        "roi_on_deployed_capital": (
            float(pnl.sum() / capital.sum()) if capital.sum() else None
        ),
        "profit_factor": (
            float(positive.sum() / -negative.sum()) if negative.sum() else None
        ),
        "max_drawdown_dollars": max_drawdown(pnl),
        "profitable_trade_fraction": float((pnl > 0).mean()) if len(frame) else None,
    }
    if stress:
        result["stress_prices_capped_at_one"] = int(
            frame["stress_price_capped_at_one"].sum()
        )
    return result


def daily_series(frame: pd.DataFrame) -> pd.DataFrame:
    daily = frame.groupby("date", as_index=False).agg(
        trades=("pnl", "size"),
        wins=("won", "sum"),
        money_deployed_dollars=("capital_deployed", "sum"),
        net_profit_dollars=("pnl", "sum"),
    )
    calendar = pd.DataFrame({
        "date": pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    })
    daily = calendar.merge(daily, on="date", how="left").fillna(0)
    daily["cumulative_money_deployed_dollars"] = daily[
        "money_deployed_dollars"
    ].cumsum()
    daily["cumulative_net_profit_dollars"] = daily["net_profit_dollars"].cumsum()
    peak = daily["cumulative_net_profit_dollars"].cummax()
    daily["drawdown_dollars"] = peak - daily["cumulative_net_profit_dollars"]
    daily["rolling_14_day_profit_dollars"] = daily[
        "net_profit_dollars"
    ].rolling(14, min_periods=1).sum()
    return daily


def block_bootstrap(
    daily: pd.DataFrame,
    *,
    samples: int,
    seed: int,
    block_days: int = 7,
) -> dict:
    values = daily[["net_profit_dollars", "money_deployed_dollars"]].to_numpy(float)
    length = len(values)
    starts = np.arange(max(1, length - block_days + 1))
    blocks_needed = int(np.ceil(length / block_days))
    rng = np.random.default_rng(seed)
    totals = np.empty(samples)
    rois = np.empty(samples)
    for index in range(samples):
        chosen = rng.choice(starts, size=blocks_needed, replace=True)
        sample = np.concatenate([
            values[start:start + block_days] for start in chosen
        ])[:length]
        totals[index] = sample[:, 0].sum()
        deployed = sample[:, 1].sum()
        rois[index] = totals[index] / deployed if deployed else np.nan
    return {
        "block_days": block_days,
        "samples": samples,
        "net_profit_95pct_interval_dollars": [
            float(value) for value in np.quantile(totals, [0.025, 0.975])
        ],
        "roi_95pct_interval": [
            float(value) for value in np.nanquantile(rois, [0.025, 0.975])
        ],
        "probability_net_profit_positive": float(np.mean(totals > 0)),
    }


def group_summaries(frame: pd.DataFrame, column: str) -> dict:
    return {
        str(name): summarize(group)
        for name, group in frame.groupby(column, sort=True)
    }


def sensitivity(frame: pd.DataFrame) -> list[dict]:
    output = []
    for penalty in np.arange(0.0, 3.01, 0.25):
        selected = select_penalty(frame, float(penalty))
        output.append({"penalty": float(penalty), **summarize(selected)})
    return output


def execution_stress(frame: pd.DataFrame) -> list[dict]:
    output = []
    for slippage in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10):
        for fee_multiplier in (1.0, 1.5, 2.0):
            stressed = economics(
                frame, slippage=slippage, fee_multiplier=fee_multiplier,
            )
            output.append({
                "slippage_dollars": slippage,
                "fee_multiplier": fee_multiplier,
                **summarize(stressed, stress=True),
            })
    return output


def probability_haircuts(frame: pd.DataFrame, penalty: float) -> list[dict]:
    output = []
    for retained in (1.0, 0.75, 0.50, 0.25, 0.0):
        selected = select_penalty(frame, penalty, edge_retention=retained)
        output.append({
            "model_market_edge_retained": retained,
            **summarize(selected),
        })
    return output


def break_even_slippage(frame: pd.DataFrame) -> float | None:
    for slippage in np.arange(0.01, 0.251, 0.001):
        stressed = economics(frame, slippage=float(slippage), fee_multiplier=1.0)
        if stressed["stress_pnl"].sum() <= 0:
            return float(slippage)
    return None


def plot_profitability(
    all_rows: pd.DataFrame,
    selected: pd.DataFrame,
    daily: pd.DataFrame,
    output_dir: Path,
) -> None:
    width, height = 1500, 1080
    left, right = 120, 1440
    panels = ((145, 410), (525, 230), (840, 135))
    start, end = daily["date"].min(), daily["date"].max()
    total_days = max(1, (end - start).days)

    def sx(value: pd.Timestamp) -> float:
        return left + (value - start).days / total_days * (right - left)

    def sy(value: float, low: float, high: float, top: float, panel_height: float) -> float:
        return top + panel_height - (value - low) / (high - low) * panel_height

    def path(series: pd.DataFrame, column: str, bounds, panel) -> str:
        top, panel_height = panel
        points = [
            f"{sx(row.date):.2f},{sy(float(getattr(row, column)), *bounds, top, panel_height):.2f}"
            for row in series.itertuples()
        ]
        return "M " + " L ".join(points)

    penalty_series = {}
    colors = {0.0: "#777777", 1.0: "#d97706", 1.5: "#167d55"}
    for penalty in colors:
        penalty_series[penalty] = daily_series(select_penalty(all_rows, penalty))
    cumulative_values = np.concatenate([
        value["cumulative_net_profit_dollars"].to_numpy(float)
        for value in penalty_series.values()
    ])
    cumulative_bounds = (
        min(0.0, float(cumulative_values.min())) - 5,
        float(cumulative_values.max()) + 8,
    )
    daily_limit = max(
        1.0,
        float(np.abs(daily["net_profit_dollars"]).max()),
        float(np.abs(daily["rolling_14_day_profit_dollars"] / 14).max()),
    ) * 1.1
    drawdown_max = max(1.0, float(daily["drawdown_dollars"].max()) * 1.1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;letter-spacing:0;fill:#242424}'
        '.title{font-size:30px;font-weight:700}.subtitle{font-size:16px;fill:#555}'
        '.axis{font-size:14px;fill:#555}.label{font-size:16px;font-weight:700}'
        '.legend{font-size:14px;fill:#333}</style>',
        f'<rect width="{width}" height="{height}" fill="#fafafa"/>',
        '<text x="120" y="52" class="title">Strong Confidence Penalty: Profitability Over Time</text>',
        '<text x="120" y="82" class="subtitle">Actual 2026 quote snapshots; one YES contract; taker fees and slippage included</text>',
    ]

    for top, panel_height in panels:
        parts.append(
            f'<rect x="{left}" y="{top}" width="{right-left}" height="{panel_height}" '
            'fill="#fff" stroke="#d4d4d4" rx="4"/>'
        )

    top, panel_height = panels[0]
    for tick in np.linspace(*cumulative_bounds, 5):
        y = sy(float(tick), *cumulative_bounds, top, panel_height)
        parts.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#e8e8e8"/>',
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" class="axis">${tick:.0f}</text>',
        ])
    for penalty, series in penalty_series.items():
        parts.append(
            f'<path d="{path(series, "cumulative_net_profit_dollars", cumulative_bounds, panels[0])}" '
            f'fill="none" stroke="{colors[penalty]}" stroke-width="'
            f'{4 if penalty == 1.5 else 2.2}" opacity="{1 if penalty == 1.5 else 0.72}"/>'
        )
    parts.append('<text x="140" y="172" class="label">Cumulative net profit</text>')
    legend_x = 670
    for index, penalty in enumerate(colors):
        x = legend_x + index * 245
        count = len(select_penalty(all_rows, penalty))
        parts.extend([
            f'<line x1="{x}" y1="170" x2="{x+38}" y2="170" stroke="{colors[penalty]}" stroke-width="4"/>',
            f'<text x="{x+48}" y="175" class="legend">{penalty:g}x penalty ({count:,})</text>',
        ])

    top, panel_height = panels[1]
    zero_y = sy(0, -daily_limit, daily_limit, top, panel_height)
    bar_width = max(1.5, (right - left) / max(1, len(daily)) * 0.82)
    for row in daily.itertuples():
        value = float(row.net_profit_dollars)
        y = sy(value, -daily_limit, daily_limit, top, panel_height)
        color = "#2b8c67" if value >= 0 else "#c84a43"
        parts.append(
            f'<rect x="{sx(row.date)-bar_width/2:.2f}" y="{min(y, zero_y):.2f}" '
            f'width="{bar_width:.2f}" height="{max(0.7, abs(zero_y-y)):.2f}" fill="{color}" opacity="0.78"/>'
        )
    rolling = daily.copy()
    rolling["rolling_daily"] = rolling["rolling_14_day_profit_dollars"] / 14
    parts.extend([
        f'<line x1="{left}" y1="{zero_y:.2f}" x2="{right}" y2="{zero_y:.2f}" stroke="#555"/>',
        f'<path d="{path(rolling, "rolling_daily", (-daily_limit, daily_limit), panels[1])}" fill="none" stroke="#222" stroke-width="2.2"/>',
        '<text x="140" y="552" class="label">Daily net profit</text>',
        '<text x="330" y="552" class="legend">Black line: 14-day average</text>',
        f'<text x="{left-12}" y="{top+8}" text-anchor="end" class="axis">${daily_limit:.0f}</text>',
        f'<text x="{left-12}" y="{top+panel_height}" text-anchor="end" class="axis">-${daily_limit:.0f}</text>',
    ])

    top, panel_height = panels[2]
    drawdown_points = [f"{left},{top}"] + [
        f"{sx(row.date):.2f},{sy(-float(row.drawdown_dollars), -drawdown_max, 0, top, panel_height):.2f}"
        for row in daily.itertuples()
    ] + [f"{right},{top}"]
    parts.extend([
        f'<polygon points="{" ".join(drawdown_points)}" fill="#b23a48" opacity="0.68"/>',
        '<text x="140" y="868" class="label">Drawdown from prior profit peak</text>',
        f'<text x="{left-12}" y="{top+panel_height}" text-anchor="end" class="axis">-${drawdown_max:.0f}</text>',
    ])

    month_ticks = pd.date_range(start.normalize().replace(day=1), end, freq="MS")
    for tick in month_ticks:
        x = sx(max(tick, start))
        parts.extend([
            f'<line x1="{x:.2f}" y1="{panels[2][0]+panels[2][1]}" x2="{x:.2f}" y2="{panels[2][0]+panels[2][1]+8}" stroke="#555"/>',
            f'<text x="{x:.2f}" y="{panels[2][0]+panels[2][1]+30}" text-anchor="middle" class="axis">{tick.strftime("%b")}</text>',
        ])
    parts.extend([
        f'<text x="{right}" y="1050" text-anchor="end" class="subtitle">'
        'Strong rule: consensus probability - 1.5 x model spread &gt; all-in cost</text>',
        '</svg>',
    ])
    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = output_dir / "profitability_over_time.svg"
    svg_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    render_svg_to_png(svg_path, output_dir / "profitability_over_time.png")


class RsvgDimensionData(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("em", ctypes.c_double),
        ("ex", ctypes.c_double),
    ]


def render_svg_to_png(source: Path, output: Path) -> None:
    rsvg = ctypes.CDLL("librsvg-2.so.2")
    cairo = ctypes.CDLL("libcairo.so.2")
    gobject = ctypes.CDLL("libgobject-2.0.so.0")
    rsvg.rsvg_handle_new_from_file.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p),
    ]
    rsvg.rsvg_handle_new_from_file.restype = ctypes.c_void_p
    rsvg.rsvg_handle_get_dimensions.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(RsvgDimensionData),
    ]
    rsvg.rsvg_handle_render_cairo.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rsvg.rsvg_handle_render_cairo.restype = ctypes.c_int
    cairo.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cairo.cairo_image_surface_create.restype = ctypes.c_void_p
    cairo.cairo_create.argtypes = [ctypes.c_void_p]
    cairo.cairo_create.restype = ctypes.c_void_p
    cairo.cairo_surface_write_to_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cairo.cairo_surface_write_to_png.restype = ctypes.c_int
    cairo.cairo_destroy.argtypes = [ctypes.c_void_p]
    cairo.cairo_surface_destroy.argtypes = [ctypes.c_void_p]
    gobject.g_object_unref.argtypes = [ctypes.c_void_p]

    error = ctypes.c_void_p()
    handle = rsvg.rsvg_handle_new_from_file(
        str(source.resolve()).encode(), ctypes.byref(error),
    )
    if not handle:
        raise RuntimeError("librsvg could not open the profitability SVG")
    dimensions = RsvgDimensionData()
    rsvg.rsvg_handle_get_dimensions(handle, ctypes.byref(dimensions))
    surface = cairo.cairo_image_surface_create(0, dimensions.width, dimensions.height)
    context = cairo.cairo_create(surface)
    try:
        if not rsvg.rsvg_handle_render_cairo(handle, context):
            raise RuntimeError("librsvg could not render the profitability SVG")
        status = cairo.cairo_surface_write_to_png(
            surface, str(output.resolve()).encode(),
        )
        if status:
            raise RuntimeError(f"Cairo PNG write failed with status {status}")
    finally:
        cairo.cairo_destroy(context)
        cairo.cairo_surface_destroy(surface)
        gobject.g_object_unref(handle)


def main() -> int:
    args = parse_args()
    frame = load_rows(args)
    selected = select_penalty(frame, args.penalty)
    daily = daily_series(selected)
    selected = selected.copy()
    selected["month"] = selected["date"].dt.strftime("%Y-%m")

    midpoint = selected["date"].sort_values().iloc[len(selected) // 2]
    temporal_halves = {
        f"through_{midpoint.date()}": summarize(selected[selected["date"] <= midpoint]),
        f"after_{midpoint.date()}": summarize(selected[selected["date"] > midpoint]),
    }
    stress = execution_stress(selected)
    base_stress = next(
        row for row in stress
        if row["slippage_dollars"] == 0.01 and row["fee_multiplier"] == 1.0
    )
    summary = {
        "status": "exploratory_not_yet_safe_for_deployment",
        "period": {
            "start": str(frame["date"].min().date()),
            "end": str(frame["date"].max().date()),
        },
        "rule": {
            "penalty": args.penalty,
            "definition": (
                "component mean probability - penalty*component probability "
                "standard deviation > YES ask + slippage + taker fee"
            ),
            "selection_warning": (
                "the 1.5 penalty was inspected on this same 2026 period; it must be "
                "selected and frozen on pre-2025 walk-forward predictions before use"
            ),
        },
        "base_result": summarize(selected),
        "base_economics_recomputed": base_stress,
        "seven_day_block_bootstrap": block_bootstrap(
            daily,
            samples=args.bootstrap_samples,
            seed=args.seed,
        ),
        "monthly": group_summaries(selected, "month"),
        "temporal_halves": temporal_halves,
        "by_kind": group_summaries(selected, "kind"),
        "by_site": group_summaries(selected, "site"),
        "penalty_sensitivity": sensitivity(frame),
        "fixed_trade_execution_stress": stress,
        "probability_edge_haircuts": probability_haircuts(frame, args.penalty),
        "approximate_break_even_total_slippage_dollars": break_even_slippage(selected),
        "artifacts": {
            "daily_csv": str(args.output_dir / "daily_profitability.csv"),
            "selected_trades_csv": str(args.output_dir / "selected_trades.csv"),
            "plot_png": str(args.output_dir / "profitability_over_time.png"),
            "plot_svg": str(args.output_dir / "profitability_over_time.svg"),
        },
    }
    atomic_csv(args.output_dir / "daily_profitability.csv", daily)
    atomic_csv(args.output_dir / "selected_trades.csv", selected)
    atomic_json(args.output_dir / "summary.json", summary)
    plot_profitability(frame, selected, daily, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
