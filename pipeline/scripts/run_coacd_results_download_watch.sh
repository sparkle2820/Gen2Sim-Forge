#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:?set REMOTE_HOST}"
REMOTE_USER="${REMOTE_USER:?set REMOTE_USER}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_KEY="${REMOTE_KEY:?set REMOTE_KEY}"
REMOTE_EXPANDED_ROOT="${REMOTE_EXPANDED_ROOT:?set REMOTE_EXPANDED_ROOT}"
REMOTE_AUTOPILOT_ROOT="${REMOTE_AUTOPILOT_ROOT:?set REMOTE_AUTOPILOT_ROOT}"
LOCAL_RESULTS_ROOT="${LOCAL_RESULTS_ROOT:?set LOCAL_RESULTS_ROOT}"
POLL_SECONDS="${POLL_SECONDS:-60}"

if [[ ! "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "POLL_SECONDS must be a positive integer" >&2
  exit 2
fi
if [[ ! -f "$REMOTE_KEY" ]]; then
  echo "REMOTE_KEY does not exist: $REMOTE_KEY" >&2
  exit 2
fi

SSH=(
  ssh -i "$REMOTE_KEY" -p "$REMOTE_PORT" -l "$REMOTE_USER"
  -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST"
)
RSYNC_RSH="ssh -i $REMOTE_KEY -p $REMOTE_PORT -l $REMOTE_USER -o BatchMode=yes -o ConnectTimeout=10"
export RSYNC_RSH

mkdir -p "$LOCAL_RESULTS_ROOT"
exec 9>"$LOCAL_RESULTS_ROOT/.download_watch.lock"
if ! flock -n 9; then
  echo "another result downloader owns $LOCAL_RESULTS_ROOT" >&2
  exit 3
fi

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

remote_complete() {
  "${SSH[@]}" test -f "$REMOTE_EXPANDED_ROOT/expanded_mcts_sweep.done" \
    -a -f "$REMOTE_AUTOPILOT_ROOT/autopilot.done"
}

while ! remote_complete 2>/dev/null; do
  log "waiting for expanded MCTS and qualification completion"
  sleep "$POLL_SECONDS"
done

mkdir -p "$LOCAL_RESULTS_ROOT/expanded" "$LOCAL_RESULTS_ROOT/autopilot"
until rsync -a --partial --delay-updates \
  "$REMOTE_HOST:$REMOTE_EXPANDED_ROOT/combined_reports/" \
  "$LOCAL_RESULTS_ROOT/expanded/combined_reports/"; do
  log "expanded report download failed; retrying"
  sleep "$POLL_SECONDS"
done
until rsync -a --partial --delay-updates \
  "$REMOTE_HOST:$REMOTE_EXPANDED_ROOT/expanded_mcts_sweep.done" \
  "$LOCAL_RESULTS_ROOT/expanded/"; do
  log "expanded completion marker download failed; retrying"
  sleep "$POLL_SECONDS"
done
until rsync -a --partial --delay-updates \
  --include='*/' \
  --include='*.json' --include='*.csv' --include='*.md' \
  --include='*.png' --include='*.log' \
  --exclude='*' \
  "$REMOTE_HOST:$REMOTE_AUTOPILOT_ROOT/" \
  "$LOCAL_RESULTS_ROOT/autopilot/"; do
  log "qualification report and image download failed; retrying"
  sleep "$POLL_SECONDS"
done

python3 - "$LOCAL_RESULTS_ROOT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
expanded = json.loads(
    (root / "expanded/expanded_mcts_sweep.done").read_text(encoding="utf-8")
)
autopilot = json.loads(
    (root / "autopilot/autopilot.done").read_text(encoding="utf-8")
)
report = json.loads(
    (root / "autopilot/reports/autopilot_report.json").read_text(encoding="utf-8")
)
if expanded.get("incomplete_configurations") != 0:
    raise SystemExit(f"expanded sweep is incomplete: {expanded}")
if autopilot.get("candidate_count") != report.get("candidate_count"):
    raise SystemExit("autopilot marker and report candidate counts differ")
required = (
    "all_assets_hulls_vs_throughput_ratio.png",
    "all_assets_hausdorff_vs_throughput_ratio.png",
    "candidate_results.csv",
    "dynamic_pareto.csv",
)
for name in required:
    path = root / "autopilot/reports" / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing or empty downloaded report: {path}")
print(
    f"validated {expanded['complete_configurations']} MCTS configurations, "
    f"{report['candidate_count']} qualified candidates, "
    f"{report['dynamic_pareto_count']} dynamic Pareto points"
)
PY

date -u +downloaded_at=%Y-%m-%dT%H:%M:%SZ >"$LOCAL_RESULTS_ROOT/download.done"
log "validated reports, images and logs downloaded to $LOCAL_RESULTS_ROOT"
