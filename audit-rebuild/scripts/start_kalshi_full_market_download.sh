#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_root="$(pwd)"
session_name="kalshi-full-market"
log_path="$repo_root/artifacts/logs/kalshi-full-market.log"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for a detached overnight download" >&2
  exit 1
fi
if tmux has-session -t "$session_name" 2>/dev/null; then
  echo "tmux session already running: $session_name"
  echo "Log: $log_path"
  exit 0
fi

mkdir -p -- "$(dirname -- "$log_path")"
printf -v quoted_root "%q" "$repo_root"
printf -v quoted_log "%q" "$log_path"
tmux new-session -d -s "$session_name" \
  "cd $quoted_root && env PYTHONPATH=src .venv/bin/python scripts/download_kalshi_microstructure.py --output-dir data/kalshi/microstructure-full --window-mode market_lifetime --newest-first --market-workers 6 --checkpoint-dates 1 >> $quoted_log 2>&1"

echo "Started detached tmux session: $session_name"
echo "Log: $log_path"
echo "Follow: tail -f $log_path"
echo "Attach: tmux attach -t $session_name"
