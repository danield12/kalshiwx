#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_root="$(pwd)"
session_name="asos-gap-repair"
log_path="$repo_root/artifacts/logs/asos-gap-repair.log"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for a detached download" >&2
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
  "cd $quoted_root && env PYTHONPATH=src .venv/bin/python scripts/retry_failed_asos.py >> $quoted_log 2>&1"

echo "Started detached tmux session: $session_name"
echo "Log: $log_path"
echo "Follow: tail -f $log_path"
