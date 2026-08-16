#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_runtime="${KALSHIWX_PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_runtime" ]]; then
  echo "Python runtime is missing or not executable: $python_runtime" >&2
  exit 1
fi

mkdir -p data/kalshi artifacts/logs
lock_dir="data/kalshi/.replay-acquisition.lock"
if ! mkdir "$lock_dir" 2>/dev/null; then
  echo "Replay acquisition is already running (or has a stale lock): $lock_dir" >&2
  exit 1
fi
trap 'rmdir "$lock_dir" 2>/dev/null || true' EXIT INT TERM

export PYTHONPATH=src
start_date="2021-08-01"
end_date="2026-08-12"

"$python_runtime" scripts/download_kalshi_backtest.py \
  --output-dir data/kalshi/backtest \
  --start-date "$start_date" \
  --end-date "$end_date" \
  --download-workers 24 \
  --date-workers 1 \
  --max-get-rate 5 \
  --checkpoint-dates 10

# Decision-quote caches omit markets without a usable cutoff quote and are not
# a complete settlement source.  Archive every raw paginated market-definition
# response separately before any P&L corpus is finalized.
"$python_runtime" scripts/download_kalshi_settlement_archive.py \
  --output-dir data/kalshi/finalized-market-archive \
  --start-date "$start_date" \
  --end-date "$end_date" \
  --max-get-rate 5

"$python_runtime" scripts/download_kalshi_fee_schedules.py \
  --quote-dir data/kalshi/backtest \
  --output data/kalshi/backtest/fee-schedules.json \
  --workers 9 \
  --max-get-rate 5

"$python_runtime" scripts/download_kalshi_microstructure.py \
  --quote-dir data/kalshi/backtest \
  --output-dir data/kalshi/microstructure \
  --start-date "$start_date" \
  --end-date "$end_date" \
  --hours-before 6 \
  --hours-after 2 \
  --window-mode fixed \
  --max-storage-gb 900 \
  --reserve-free-gb 50 \
  --market-workers 9 \
  --date-workers 4 \
  --max-get-rate 5 \
  --checkpoint-dates 1

"$python_runtime" scripts/prepare_kalshi_profitability.py \
  --microstructure-dir data/kalshi/microstructure \
  --quote-dir data/kalshi/backtest \
  --output-dir data/kalshi/profitability-microstructure

"$python_runtime" scripts/finalize_kalshi_replay_corpus.py \
  --quote-dir data/kalshi/backtest \
  --microstructure-dir data/kalshi/microstructure \
  --execution-dir data/kalshi/profitability-microstructure \
  --fee-schedule data/kalshi/backtest/fee-schedules.json \
  --settlement-archive data/kalshi/finalized-market-archive/manifest.json \
  --start-date "$start_date" \
  --end-date "$end_date" \
  --output data/kalshi/replay-corpus-manifest.json
