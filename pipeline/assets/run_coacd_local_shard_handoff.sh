#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ASSET_PYTHON="${ASSET_PYTHON:-$(command -v python)}"
CANONICAL_SOURCE_ROOT="${CANONICAL_SOURCE_ROOT:?set CANONICAL_SOURCE_ROOT}"
BACKGROUND_REPORT="${BACKGROUND_REPORT:?set BACKGROUND_REPORT}"
LOCAL_CAP20_SWEEP_ROOT="${LOCAL_CAP20_SWEEP_ROOT:?set LOCAL_CAP20_SWEEP_ROOT}"
LOCAL_CAP18_SWEEP_ROOT="${LOCAL_CAP18_SWEEP_ROOT:?set LOCAL_CAP18_SWEEP_ROOT}"
REMOTE_HOST="${REMOTE_HOST:?set REMOTE_HOST}"
REMOTE_USER="${REMOTE_USER:?set REMOTE_USER}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_KEY="${REMOTE_KEY:?set REMOTE_KEY}"
REMOTE_SWEEP_ROOT="${REMOTE_SWEEP_ROOT:?set REMOTE_SWEEP_ROOT}"
FINAL_REPORT_DEST="${FINAL_REPORT_DEST:?set FINAL_REPORT_DEST}"
CPU_AFFINITIES="${CPU_AFFINITIES:-16-19 20-23}"
POLL_SECONDS="${POLL_SECONDS:-60}"

THRESHOLD="${THRESHOLD:-0.005}"
REAL_METRIC="${REAL_METRIC:-true}"
MCTS_MAX_DEPTH="${MCTS_MAX_DEPTH:-5}"
MCTS_NODES="${MCTS_NODES:-40}"
MCTS_ITERATIONS="${MCTS_ITERATIONS:-250}"
PREPROCESS_RESOLUTION="${PREPROCESS_RESOLUTION:-50}"
HAUSDORFF_RESOLUTION="${HAUSDORFF_RESOLUTION:-2000}"
MAX_CH_VERTEX="${MAX_CH_VERTEX:-64}"
SEED="${SEED:-0}"
NICE="${NICE:-19}"
HAUSDORFF_SAMPLES="${HAUSDORFF_SAMPLES:-5000}"
HAUSDORFF_VERTEX_SAMPLES="${HAUSDORFF_VERTEX_SAMPLES:-5000}"
HAUSDORFF_SEED="${HAUSDORFF_SEED:-0}"

SSH=(
  ssh -i "$REMOTE_KEY" -p "$REMOTE_PORT" -l "$REMOTE_USER"
  -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST"
)
RSYNC_RSH="ssh -i $REMOTE_KEY -p $REMOTE_PORT -l $REMOTE_USER -o BatchMode=yes -o ConnectTimeout=10"
export RSYNC_RSH

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

case "$REAL_METRIC" in
  true | false) ;;
  *) echo "REAL_METRIC must be true or false" >&2; exit 2 ;;
esac

validate_cap() {
  local cap_root=$1
  "$ASSET_PYTHON" - "$cap_root" "$REAL_METRIC" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
expected_real_metric = sys.argv[2] == "true"
inventory = json.loads((root / "inventory.json").read_text())
expected = {item["asset"]: item["canonical_sha256"] for item in inventory["assets"]}
progress = json.loads((root / "progress.json").read_text())
if len(expected) != 41 or progress.get("successes") != 41:
    raise SystemExit(f"incomplete cap root: {progress}")
if progress.get("failures") != 0 or progress.get("pending") != 0:
    raise SystemExit(f"failed or pending cap root: {progress}")
records = sorted((root / "records").glob("*/*.json"))
if len(records) != 41:
    raise SystemExit(f"expected 41 records, got {len(records)}")
for path in records:
    record = json.loads(path.read_text())
    asset = record.get("asset")
    if (record.get("status") != "success"
            or record.get("input_sha256") != expected.get(asset)
            or bool(record.get("real_metric", False)) != expected_real_metric):
        raise SystemExit(f"invalid record: {path}")
    index = root / "coacd" / asset / "t0.005" / "index.json"
    if not index.is_file():
        raise SystemExit(f"missing index: {index}")
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    if digest != record.get("index_sha256"):
        raise SystemExit(f"index hash mismatch: {index}")
print(f"validated {root}: 41/41 records and artifact hashes")
PY
}

validate_remote_cap() {
  local remote_cap=$1
  "${SSH[@]}" python3 - "$remote_cap" "$REAL_METRIC" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
expected_real_metric = sys.argv[2] == "true"
inventory = json.loads((root / "inventory.json").read_text())
expected = {item["asset"]: item["canonical_sha256"] for item in inventory["assets"]}
progress = json.loads((root / "progress.json").read_text())
if len(expected) != 41 or progress.get("successes") != 41:
    raise SystemExit(f"incomplete remote cap root: {progress}")
if progress.get("failures") != 0 or progress.get("pending") != 0:
    raise SystemExit(f"failed or pending remote cap root: {progress}")
records = sorted((root / "records").glob("*/*.json"))
if len(records) != 41:
    raise SystemExit(f"expected 41 remote records, got {len(records)}")
for path in records:
    record = json.loads(path.read_text())
    asset = record.get("asset")
    if (record.get("status") != "success"
            or record.get("input_sha256") != expected.get(asset)
            or bool(record.get("real_metric", False)) != expected_real_metric):
        raise SystemExit(f"invalid remote record: {path}")
    index = root / "coacd" / asset / "t0.005" / "index.json"
    if not index.is_file():
        raise SystemExit(f"missing remote index: {index}")
    digest = hashlib.sha256(index.read_bytes()).hexdigest()
    if digest != record.get("index_sha256"):
        raise SystemExit(f"remote index hash mismatch: {index}")
print(f"validated {root}: 41/41 records and artifact hashes")
PY
}

wait_for_cap() {
  local sweep_root=$1
  local cap=$2
  local marker="$sweep_root/hull_cap_curve.done"
  local progress="$sweep_root/cap_$(printf '%03d' "$cap")/progress.json"
  while [[ ! -f "$marker" ]]; do
    if [[ -f "$progress" ]]; then
      log "waiting for cap $cap: $(tr -d '\n' <"$progress")"
    else
      log "waiting for cap $cap: no progress file yet"
    fi
    sleep "$POLL_SECONDS"
  done
}

sync_cap() {
  local sweep_root=$1
  local cap=$2
  local slug
  slug=$(printf '%03d' "$cap")
  local local_cap="$sweep_root/cap_$slug"
  local remote_cap="$REMOTE_SWEEP_ROOT/cap_$slug"

  validate_cap "$local_cap"
  until rsync -a --partial --delay-updates \
    --exclude=/inputs \
    --exclude=/.curve_generate.lock \
    --exclude=/local_shard_lock.pid \
    --exclude=/local_shard_lock.log \
    "$local_cap/" "$REMOTE_HOST:$remote_cap/"; do
    log "cap $cap rsync failed; retrying"
    sleep "$POLL_SECONDS"
  done
  validate_remote_cap "$remote_cap"
  "${SSH[@]}" bash -s -- "$remote_cap" <<'SH'
set -euo pipefail
root=$1
if [[ -s "$root/local_shard_lock.pid" ]]; then
  pid=$(cat "$root/local_shard_lock.pid")
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
  fi
  mv "$root/local_shard_lock.pid" "$root/local_shard_lock.pid.released"
fi
date -u +synced_at=%Y-%m-%dT%H:%M:%SZ >"$root/local_shard_synced"
SH
  log "cap $cap synchronized and remote guard released"
}

remote_sweep_complete() {
  "${SSH[@]}" test -f "$REMOTE_SWEEP_ROOT/hull_cap_curve.done"
}

remote_progress_summary() {
  "${SSH[@]}" python3 - "$REMOTE_SWEEP_ROOT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
parts = []
for cap in (10, 12, 15, 18, 20):
    path = root / f"cap_{cap:03d}" / "progress.json"
    if not path.is_file():
        parts.append(f"cap{cap}=absent")
        continue
    value = json.loads(path.read_text())
    parts.append(
        f"cap{cap}={value.get('successes', 0)}/41"
        f"/f{value.get('failures', 0)}/p{value.get('pending', 41)}"
    )
print(" ".join(parts))
PY
}

validate_final_report() {
  local report_root=$1
  "$ASSET_PYTHON" - "$report_root" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
report = json.loads((root / "hull_cap_curve_points.json").read_text())
if report.get("caps") != [10, 12, 15, 18, 20]:
    raise SystemExit(f"unexpected caps: {report.get('caps')}")
if report.get("quality_metric", {}).get("algorithm") != "sampled_symmetric_surface_hausdorff_v2":
    raise SystemExit(f"unexpected metric: {report.get('quality_metric')}")
sweep = [item for item in report.get("records", []) if item.get("source_kind") == "hull_cap_sweep"]
if len(sweep) != 205:
    raise SystemExit(f"expected 205 hull-cap points, got {len(sweep)}")
assets = report.get("asset_summary", [])
if len(assets) != 41 or any(item.get("sweep_status") != "complete" for item in assets):
    raise SystemExit("asset summary is not 41/41 complete")
for name in (
    "all_assets_hull_count_vs_hausdorff_mm.png",
    "all_assets_hull_count_vs_hausdorff_normalized.png",
    "asset_status.csv",
    "asset_status.md",
    "hull_cap_curve_points.csv",
):
    path = root / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"missing or empty final report artifact: {path}")
print(f"validated final report: {len(sweep)}/205 sweep points, {len(assets)}/41 assets")
PY
}

download_final_report() {
  while ! remote_sweep_complete; do
    summary=$(remote_progress_summary 2>/dev/null || printf 'LXC temporarily unreachable')
    log "waiting for remote final report: $summary"
    sleep "$POLL_SECONDS"
  done
  mkdir -p "$FINAL_REPORT_DEST"
  until rsync -a --partial --delay-updates \
    "$REMOTE_HOST:$REMOTE_SWEEP_ROOT/reports/" "$FINAL_REPORT_DEST/"; do
    log "final report download failed; retrying"
    sleep "$POLL_SECONDS"
  done
  validate_final_report "$FINAL_REPORT_DEST"
  date -u +downloaded_at=%Y-%m-%dT%H:%M:%SZ >"$FINAL_REPORT_DEST/final_report_download.done"
  log "validated final report downloaded to $FINAL_REPORT_DEST"
}

run_cap18() {
  if [[ -f "$LOCAL_CAP18_SWEEP_ROOT/hull_cap_curve.done" ]]; then
    return
  fi
  log "starting resumable local cap 18 shard"
  env \
    REPO_ROOT="$REPO_ROOT" \
    SWEEP_ROOT="$LOCAL_CAP18_SWEEP_ROOT" \
    ASSET_PYTHON="$ASSET_PYTHON" \
    BACKGROUND_REPORT="$BACKGROUND_REPORT" \
    CANONICAL_SOURCE_ROOT="$CANONICAL_SOURCE_ROOT" \
    CAPS=18 \
    CPU_AFFINITIES="$CPU_AFFINITIES" \
    THRESHOLD="$THRESHOLD" \
    REAL_METRIC="$REAL_METRIC" \
    MCTS_MAX_DEPTH="$MCTS_MAX_DEPTH" \
    MCTS_NODES="$MCTS_NODES" \
    MCTS_ITERATIONS="$MCTS_ITERATIONS" \
    PREPROCESS_RESOLUTION="$PREPROCESS_RESOLUTION" \
    HAUSDORFF_RESOLUTION="$HAUSDORFF_RESOLUTION" \
    MAX_CH_VERTEX="$MAX_CH_VERTEX" \
    SEED="$SEED" \
    NICE="$NICE" \
    HAUSDORFF_SAMPLES="$HAUSDORFF_SAMPLES" \
    HAUSDORFF_VERTEX_SAMPLES="$HAUSDORFF_VERTEX_SAMPLES" \
    HAUSDORFF_SEED="$HAUSDORFF_SEED" \
    POLL_SECONDS=30 \
    HEARTBEAT_SECONDS=900 \
    bash "$REPO_ROOT/scripts/run_coacd_hull_cap_curve_supervisor.sh"
}

wait_for_cap "$LOCAL_CAP20_SWEEP_ROOT" 20
sync_cap "$LOCAL_CAP20_SWEEP_ROOT" 20
run_cap18
wait_for_cap "$LOCAL_CAP18_SWEEP_ROOT" 18
sync_cap "$LOCAL_CAP18_SWEEP_ROOT" 18
date -u +completed_at=%Y-%m-%dT%H:%M:%SZ >"$LOCAL_CAP18_SWEEP_ROOT/local_shard_handoff.done"
log "local cap 20 and cap 18 handoff complete"
download_final_report
