#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo_root="$(pwd)"
session_name="kalshiwx-hrrr-snow"
log_path="$repo_root/artifacts/logs/hrrr-snow.log"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for a detached overnight download" >&2
  exit 1
fi
if tmux has-session -t "$session_name" 2>/dev/null; then
  echo "tmux session already running: $session_name"
  echo "Log: $log_path"
  exit 0
fi

command=(
  env PYTHONPATH=src
  .venv/bin/python scripts/download_hrrr_snow.py
)
if (($#)); then
  command+=("$@")
else
  command+=(
    --start-date 2019-08-24
    --end-date 2026-07-12
    --download-workers 6
  )
fi

mkdir -p -- "$(dirname -- "$log_path")"
printf -v quoted_root "%q" "$repo_root"
printf -v quoted_log "%q" "$log_path"
printf -v quoted_command "%q " "${command[@]}"
tmux new-session -d -s "$session_name" \
  "cd $quoted_root && set -o pipefail && $quoted_command 2>&1 | tee -a $quoted_log"

echo "Started detached tmux session: $session_name"
echo "Log: $log_path"
echo "Follow: tail -f $log_path"
echo "Attach: tmux attach-session -t $session_name"
