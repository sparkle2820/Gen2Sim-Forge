#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ASSET_PYTHON="${ASSET_PYTHON:-}"
if [[ -z "$ASSET_PYTHON" ]]; then
  ASSET_PYTHON=$(command -v python3 || command -v python || true)
fi
BASE_SWEEP_ROOT="${BASE_SWEEP_ROOT:?set BASE_SWEEP_ROOT}"
CANONICAL_SOURCE_ROOT="${CANONICAL_SOURCE_ROOT:?set CANONICAL_SOURCE_ROOT}"
EXPANDED_ROOT="${EXPANDED_ROOT:?set EXPANDED_ROOT}"
BACKGROUND_REPORT="${BACKGROUND_REPORT:-}"
MCTS_NODE_VALUES="${MCTS_NODE_VALUES:-50 100 250 500 1000 1500 2000}"
MCTS_ITERATION_VALUES="${MCTS_ITERATION_VALUES:-250 1000 2000}"
MCTS_CONFIGS="${MCTS_CONFIGS:-}"
CAPS="${CAPS:-10 12 15 18 20}"
CPU_AFFINITIES="${CPU_AFFINITIES:-0-3 4-7}"
MCTS_MAX_DEPTH="${MCTS_MAX_DEPTH:-5}"
THRESHOLD="${THRESHOLD:-0.005}"
REAL_METRIC="${REAL_METRIC:-true}"
PREPROCESS_RESOLUTION="${PREPROCESS_RESOLUTION:-50}"
HAUSDORFF_RESOLUTION="${HAUSDORFF_RESOLUTION:-2000}"
MAX_CH_VERTEX="${MAX_CH_VERTEX:-64}"
SEED="${SEED:-0}"
NICE="${NICE:-15}"
HAUSDORFF_SAMPLES="${HAUSDORFF_SAMPLES:-5000}"
HAUSDORFF_VERTEX_SAMPLES="${HAUSDORFF_VERTEX_SAMPLES:-5000}"
HAUSDORFF_SEED="${HAUSDORFF_SEED:-0}"
MAX_RETRIES="${MAX_RETRIES:-2}"
POLL_SECONDS="${POLL_SECONDS:-60}"

if [[ -z "$MCTS_CONFIGS" ]]; then
  for nodes in $MCTS_NODE_VALUES; do
    for iterations in $MCTS_ITERATION_VALUES; do
      MCTS_CONFIGS+="${MCTS_CONFIGS:+ }${nodes}:${iterations}"
    done
  done
fi

read -r -a CONFIG_ARRAY <<<"$MCTS_CONFIGS"
read -r -a CAP_ARRAY <<<"$CAPS"
read -r -a AFFINITY_ARRAY <<<"$CPU_AFFINITIES"

case "$MAX_RETRIES:$POLL_SECONDS:$MCTS_MAX_DEPTH" in
  *[!0-9:]*) echo "retry, poll and depth values must be nonnegative integers" >&2; exit 2 ;;
esac
if ((${#CONFIG_ARRAY[@]} == 0 || ${#CAP_ARRAY[@]} == 0 || ${#AFFINITY_ARRAY[@]} == 0)); then
  echo "MCTS_CONFIGS, CAPS and CPU_AFFINITIES must be non-empty" >&2
  exit 2
fi
if [[ -z "$ASSET_PYTHON" || ! -x "$ASSET_PYTHON" ]]; then
  echo "ASSET_PYTHON must point to an executable Python interpreter" >&2
  exit 2
fi
case "$REAL_METRIC" in
  true | false) ;;
  *) echo "REAL_METRIC must be true or false" >&2; exit 2 ;;
esac
if [[ "$REAL_METRIC" == true ]]; then
  REAL_METRIC_ARG=--real-metric
else
  REAL_METRIC_ARG=--no-real-metric
fi

declare -A CONFIG_SEEN=()
for specification in "${CONFIG_ARRAY[@]}"; do
  if [[ ! "$specification" =~ ^([0-9]+):([0-9]+)$ ]]; then
    echo "invalid MCTS configuration $specification; expected nodes:iterations" >&2
    exit 2
  fi
  nodes=${BASH_REMATCH[1]}
  iterations=${BASH_REMATCH[2]}
  if (( nodes < 50 || nodes % 50 != 0 )); then
    echo "MCTS nodes must be a positive multiple of 50: $nodes" >&2
    exit 2
  fi
  if (( iterations < 60 || iterations > 2000 )); then
    echo "MCTS iterations must be in [60, 2000]: $iterations" >&2
    exit 2
  fi
  canonical="$((10#$nodes)):$((10#$iterations))"
  if [[ -n "${CONFIG_SEEN[$canonical]:-}" ]]; then
    echo "duplicate MCTS configuration: $specification" >&2
    exit 2
  fi
  CONFIG_SEEN[$canonical]=1
done
if [[ ! -f "$CANONICAL_SOURCE_ROOT/inventory.json" || ! -d "$CANONICAL_SOURCE_ROOT/inputs" ]]; then
  echo "invalid CANONICAL_SOURCE_ROOT: $CANONICAL_SOURCE_ROOT" >&2
  exit 2
fi

mkdir -p "$EXPANDED_ROOT"
exec 9>"$EXPANDED_ROOT/.mcts_autosweep.lock"
if ! flock -n 9; then
  echo "another MCTS autosweep owns $EXPANDED_ROOT" >&2
  exit 3
fi

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

ASSET_COUNT=$("$ASSET_PYTHON" -c \
  'import json,sys; print(len(json.load(open(sys.argv[1]))["assets"]))' \
  "$CANONICAL_SOURCE_ROOT/inventory.json")
PLANNED_POINTS=$((${#CONFIG_ARRAY[@]} * ${#CAP_ARRAY[@]} * ASSET_COUNT))
log "planned MCTS matrix: ${#CONFIG_ARRAY[@]} configurations x ${#CAP_ARRAY[@]} caps x $ASSET_COUNT assets = $PLANNED_POINTS points"
log "MCTS configurations: $MCTS_CONFIGS"

while [[ ! -f "$BASE_SWEEP_ROOT/hull_cap_curve.done" ]]; do
  log "waiting for complete base hull-cap sweep: $BASE_SWEEP_ROOT"
  sleep "$POLL_SECONDS"
done

CURVE_SCRIPT="$REPO_ROOT/scripts/coacd_all_assets_curve.py"
REPORT_SCRIPT="$REPO_ROOT/scripts/coacd_hull_cap_report.py"
COMPLETE_CONFIGS=0
INCOMPLETE_CONFIGS=0

for specification in "${CONFIG_ARRAY[@]}"; do
  [[ "$specification" =~ ^([0-9]+):([0-9]+)$ ]]
  nodes=${BASH_REMATCH[1]}
  iterations=${BASH_REMATCH[2]}

  slug=$(printf 'n%04d_i%04d_d%d' "$nodes" "$iterations" "$MCTS_MAX_DEPTH")
  config_root="$EXPANDED_ROOT/$slug"
  mkdir -p "$config_root"
  "$ASSET_PYTHON" - "$config_root/configuration.json" "$slug" "$nodes" \
    "$iterations" "$MCTS_MAX_DEPTH" "$THRESHOLD" "$CAPS" "$REAL_METRIC" <<'PY'
import datetime as dt
import json
import os
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
configuration = {
    "format_version": 1,
    "slug": sys.argv[2],
    "mcts_nodes": int(sys.argv[3]),
    "mcts_iterations": int(sys.argv[4]),
    "mcts_max_depth": int(sys.argv[5]),
    "configured_threshold": float(sys.argv[6]),
    "configured_threshold_unit": "meters" if sys.argv[8] == "true" else "normalized",
    "real_metric": sys.argv[8] == "true",
    "caps": [int(value) for value in sys.argv[7].split()],
    "allow_experimental_mcts_nodes": int(sys.argv[3]) > 40,
}
now = dt.datetime.now(dt.timezone.utc).isoformat()
if path.is_file():
    previous = json.loads(path.read_text())
    changed = {
        key: (previous.get(key), value)
        for key, value in configuration.items()
        if previous.get(key) != value
    }
    if changed:
        raise SystemExit(f"refusing to reuse changed MCTS configuration {path}: {changed}")
    payload = {**previous, "last_resumed_at_utc": now}
else:
    payload = {**configuration, "created_at_utc": now}
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY

  if [[ -f "$config_root/configuration.complete" \
      && -s "$config_root/reports/hull_cap_curve_points.json" ]]; then
    log "keeping complete MCTS configuration $slug"
    COMPLETE_CONFIGS=$((COMPLETE_CONFIGS + 1))
    continue
  elif [[ -f "$config_root/configuration.complete" ]]; then
    log "completion marker for $slug has no report; rebuilding it"
  fi

  config_complete=true
  for cap in "${CAP_ARRAY[@]}"; do
    if [[ ! "$cap" =~ ^[1-9][0-9]*$ ]]; then
      echo "invalid hull cap: $cap" >&2
      exit 2
    fi
    cap_root="$config_root/cap_$(printf '%03d' "$cap")"
    mkdir -p "$cap_root"
    if [[ ! -e "$cap_root/inputs" ]]; then
      ln -s "$CANONICAL_SOURCE_ROOT/inputs" "$cap_root/inputs"
    fi
    cp "$CANONICAL_SOURCE_ROOT/inventory.json" "$cap_root/inventory.json"

    cap_complete=false
    for attempt in $(seq 0 "$MAX_RETRIES"); do
      log "running $slug cap=$cap attempt=$attempt"
      set +e
      "$ASSET_PYTHON" "$CURVE_SCRIPT" \
        --mode generate \
        --repo-root "$REPO_ROOT" \
        --artifact-root "$cap_root" \
        --asset-python "$ASSET_PYTHON" \
        --thresholds "$THRESHOLD" \
        --max-convex-hull "$cap" \
        --mcts-max-depth "$MCTS_MAX_DEPTH" \
        --mcts-nodes "$nodes" \
        --allow-experimental-mcts-nodes \
        --mcts-iterations "$iterations" \
        --preprocess-resolution "$PREPROCESS_RESOLUTION" \
        --resolution "$HAUSDORFF_RESOLUTION" \
        --pca \
        --max-ch-vertex "$MAX_CH_VERTEX" \
        --seed "$SEED" \
        --nice "$NICE" \
        --cpu-affinities "${AFFINITY_ARRAY[@]}" \
        "$REAL_METRIC_ARG" \
        --retry-failures
      generate_code=$?
      set -e
      if [[ "$generate_code" -eq 0 ]]; then
        cap_complete=true
        break
      fi
      log "$slug cap=$cap attempt=$attempt failed with code=$generate_code"
    done
    if [[ "$cap_complete" != true ]]; then
      config_complete=false
      log "$slug cap=$cap remains incomplete after retries; continuing"
    fi
  done

  report_args=(
    --sweep-root "$config_root"
    --canonical-root "$CANONICAL_SOURCE_ROOT"
    --caps "${CAP_ARRAY[@]}"
    --output-dir "$config_root/reports"
    --hausdorff-samples "$HAUSDORFF_SAMPLES"
    --hausdorff-vertex-samples "$HAUSDORFF_VERTEX_SAMPLES"
    --hausdorff-seed "$HAUSDORFF_SEED"
  )
  if [[ -n "$BACKGROUND_REPORT" ]]; then
    report_args+=(--background-report "$BACKGROUND_REPORT")
  fi
  if [[ "$config_complete" != true ]]; then
    report_args+=(--allow-incomplete)
  fi
  "$ASSET_PYTHON" "$REPORT_SCRIPT" "${report_args[@]}"

  if [[ "$config_complete" == true ]]; then
    date -u +completed_at=%Y-%m-%dT%H:%M:%SZ >"$config_root/configuration.complete"
    COMPLETE_CONFIGS=$((COMPLETE_CONFIGS + 1))
  else
    date -u +reported_at=%Y-%m-%dT%H:%M:%SZ >"$config_root/configuration.incomplete"
    INCOMPLETE_CONFIGS=$((INCOMPLETE_CONFIGS + 1))
  fi
done

"$ASSET_PYTHON" "$REPO_ROOT/scripts/coacd_mcts_sweep_report.py" \
  --base-sweep-root "$BASE_SWEEP_ROOT" \
  --expanded-root "$EXPANDED_ROOT" \
  --output-dir "$EXPANDED_ROOT/combined_reports"

SUMMARY_MARKER="$EXPANDED_ROOT/expanded_mcts_sweep.done"
if ((INCOMPLETE_CONFIGS > 0)); then
  SUMMARY_MARKER="$EXPANDED_ROOT/expanded_mcts_sweep.incomplete"
fi
"$ASSET_PYTHON" - "$SUMMARY_MARKER" \
  "$COMPLETE_CONFIGS" "$INCOMPLETE_CONFIGS" "${#CONFIG_ARRAY[@]}" <<'PY'
import datetime as dt
import json
import os
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
payload = {
    "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "complete_configurations": int(sys.argv[2]),
    "incomplete_configurations": int(sys.argv[3]),
    "planned_configurations": int(sys.argv[4]),
}
temporary = path.with_name(path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY
if ((INCOMPLETE_CONFIGS > 0)); then
  log "expanded MCTS sweep remains incomplete: $INCOMPLETE_CONFIGS/${#CONFIG_ARRAY[@]} configurations"
  exit 1
fi
log "expanded MCTS sweep and combined static report complete"
