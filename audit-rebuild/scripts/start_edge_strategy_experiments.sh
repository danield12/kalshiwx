#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_root="$(pwd)"
session_name="edge-strategy-experiments"
log_path="$repo_root/artifacts/logs/edge-strategy-experiments.log"

if [[ "${1:-}" == "--worker" ]]; then
  echo "[$(date -Is)] Starting chronological edge-strategy selection"
  env PYTHONPATH=src .venv/bin/python scripts/run_edge_strategy_experiments.py
  echo "[$(date -Is)] Edge-strategy experiments complete"
  exit 0
fi

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for a detached experiment run" >&2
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
  "cd $quoted_root && bash scripts/start_edge_strategy_experiments.sh --worker >> $quoted_log 2>&1"

echo "Started detached tmux session: $session_name"
echo "Log: $log_path"
echo "Follow: tail -f $log_path"
echo "Attach: tmux attach -t $session_name"
