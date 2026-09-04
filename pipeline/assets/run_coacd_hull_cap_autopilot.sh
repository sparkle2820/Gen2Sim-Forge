#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ASSET_PYTHON="${ASSET_PYTHON:-}"
if [[ -z "$ASSET_PYTHON" ]]; then
  ASSET_PYTHON=$(command -v python3 || command -v python || true)
fi
RUNTIME_PYTHON="${RUNTIME_PYTHON:?set RUNTIME_PYTHON}"
EXPANDED_ROOT="${EXPANDED_ROOT:?set EXPANDED_ROOT}"
AUTOPILOT_ROOT="${AUTOPILOT_ROOT:?set AUTOPILOT_ROOT}"
GPU="${GPU:-0}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MIN_WORLD_SUCCESS_RATE="${MIN_WORLD_SUCCESS_RATE:-0.875}"

if [[ -z "$ASSET_PYTHON" || ! -x "$ASSET_PYTHON" ]]; then
  echo "ASSET_PYTHON must point to an executable Python interpreter" >&2
  exit 2
fi
if [[ ! -x "$RUNTIME_PYTHON" ]]; then
  echo "RUNTIME_PYTHON must point to an executable Python interpreter" >&2
  exit 2
fi

mkdir -p "$AUTOPILOT_ROOT"
exec 9>"$AUTOPILOT_ROOT/.autopilot_watch.lock"
if ! flock -n 9; then
  echo "another autopilot owns $AUTOPILOT_ROOT" >&2
  exit 3
fi

while [[ ! -f "$EXPANDED_ROOT/expanded_mcts_sweep.done" ]]; do
  printf '%s waiting for expanded MCTS sweep\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sleep "$POLL_SECONDS"
done

"$ASSET_PYTHON" "$REPO_ROOT/scripts/coacd_hull_cap_autopilot.py" \
  --repo-root "$REPO_ROOT" \
  --static-report "$EXPANDED_ROOT/combined_reports/expanded_static_report.json" \
  --output-root "$AUTOPILOT_ROOT" \
  --asset-python "$ASSET_PYTHON" \
  --runtime-python "$RUNTIME_PYTHON" \
  --gpu "$GPU" \
  --min-world-success-rate "$MIN_WORLD_SUCCESS_RATE" \
  --gpu-poll-seconds "$POLL_SECONDS"
