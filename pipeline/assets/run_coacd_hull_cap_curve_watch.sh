#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SWEEP_ROOT="${SWEEP_ROOT:-${REPO_ROOT}/runs_flow_mjwarp/coacd_hull_cap_curve}"
ASSET_PYTHON="${ASSET_PYTHON:-$(command -v python)}"
BACKGROUND_REPORT="${BACKGROUND_REPORT:-}"
CANONICAL_SOURCE_ROOT="${CANONICAL_SOURCE_ROOT:-}"
CAPS="${CAPS:-10 12 15 18 20}"
CPU_AFFINITIES="${CPU_AFFINITIES:-0-3}"
THRESHOLD="${THRESHOLD:-0.005}"
REAL_METRIC="${REAL_METRIC:-true}"
MCTS_MAX_DEPTH="${MCTS_MAX_DEPTH:-5}"
MCTS_NODES="${MCTS_NODES:-40}"
MCTS_ITERATIONS="${MCTS_ITERATIONS:-250}"
ALLOW_EXPERIMENTAL_MCTS_NODES="${ALLOW_EXPERIMENTAL_MCTS_NODES:-false}"
PREPROCESS_RESOLUTION="${PREPROCESS_RESOLUTION:-50}"
HAUSDORFF_RESOLUTION="${HAUSDORFF_RESOLUTION:-2000}"
MAX_CH_VERTEX="${MAX_CH_VERTEX:-64}"
SEED="${SEED:-0}"
NICE="${NICE:-15}"
HAUSDORFF_SAMPLES="${HAUSDORFF_SAMPLES:-5000}"
HAUSDORFF_VERTEX_SAMPLES="${HAUSDORFF_VERTEX_SAMPLES:-5000}"
HAUSDORFF_SEED="${HAUSDORFF_SEED:-0}"

read -r -a CAP_ARRAY <<<"$CAPS"
read -r -a AFFINITY_ARRAY <<<"$CPU_AFFINITIES"
case "$ALLOW_EXPERIMENTAL_MCTS_NODES" in
  true | false) ;;
  *) echo "ALLOW_EXPERIMENTAL_MCTS_NODES must be true or false" >&2; exit 2 ;;
esac
case "$REAL_METRIC" in
  true | false) ;;
  *) echo "REAL_METRIC must be true or false" >&2; exit 2 ;;
esac
mkdir -p "$SWEEP_ROOT"
exec 9>"$SWEEP_ROOT/.hull_cap_watch.lock"
if ! flock -n 9; then
  echo "another hull-cap watcher owns $SWEEP_ROOT/.hull_cap_watch.lock" >&2
  exit 2
fi

CURVE_SCRIPT="$REPO_ROOT/scripts/coacd_all_assets_curve.py"
REPORT_SCRIPT="$REPO_ROOT/scripts/coacd_hull_cap_report.py"
if [[ -n "$CANONICAL_SOURCE_ROOT" ]]; then
  CANONICAL_ROOT="$CANONICAL_SOURCE_ROOT"
  if [[ ! -f "$CANONICAL_ROOT/inventory.json" || ! -d "$CANONICAL_ROOT/inputs" ]]; then
    echo "invalid CANONICAL_SOURCE_ROOT: $CANONICAL_ROOT" >&2
    exit 2
  fi
else
  CANONICAL_ROOT="$SWEEP_ROOT/canonical"
  "$ASSET_PYTHON" "$CURVE_SCRIPT" \
    --mode prepare \
    --repo-root "$REPO_ROOT" \
    --artifact-root "$CANONICAL_ROOT" \
    --asset-python "$ASSET_PYTHON"
fi

for cap in "${CAP_ARRAY[@]}"; do
  cap_root="$SWEEP_ROOT/cap_$(printf '%03d' "$cap")"
  mkdir -p "$cap_root"
  if [[ ! -e "$cap_root/inputs" ]]; then
    ln -s "$CANONICAL_ROOT/inputs" "$cap_root/inputs"
  fi
  cp "$CANONICAL_ROOT/inventory.json" "$cap_root/inventory.json"
  generate_args=(
    --mode generate
    --repo-root "$REPO_ROOT"
    --artifact-root "$cap_root"
    --asset-python "$ASSET_PYTHON"
    --thresholds "$THRESHOLD"
    --max-convex-hull "$cap"
    --mcts-max-depth "$MCTS_MAX_DEPTH"
    --mcts-nodes "$MCTS_NODES"
    --mcts-iterations "$MCTS_ITERATIONS"
    --preprocess-resolution "$PREPROCESS_RESOLUTION"
    --resolution "$HAUSDORFF_RESOLUTION"
    --pca
    --max-ch-vertex "$MAX_CH_VERTEX"
    --seed "$SEED"
    --nice "$NICE"
    --cpu-affinities "${AFFINITY_ARRAY[@]}"
  )
  if [[ "$ALLOW_EXPERIMENTAL_MCTS_NODES" == true ]]; then
    generate_args+=(--allow-experimental-mcts-nodes)
  fi
  if [[ "$REAL_METRIC" == true ]]; then
    generate_args+=(--real-metric)
  else
    generate_args+=(--no-real-metric)
  fi
  "$ASSET_PYTHON" "$CURVE_SCRIPT" "${generate_args[@]}"
done

report_args=(
  --sweep-root "$SWEEP_ROOT"
  --canonical-root "$CANONICAL_ROOT"
  --caps "${CAP_ARRAY[@]}"
  --hausdorff-samples "$HAUSDORFF_SAMPLES"
  --hausdorff-vertex-samples "$HAUSDORFF_VERTEX_SAMPLES"
  --hausdorff-seed "$HAUSDORFF_SEED"
)
if [[ -n "$BACKGROUND_REPORT" ]]; then
  report_args+=(--background-report "$BACKGROUND_REPORT")
fi
"$ASSET_PYTHON" "$REPORT_SCRIPT" "${report_args[@]}"

date -u +completed_at=%Y-%m-%dT%H:%M:%SZ >"$SWEEP_ROOT/hull_cap_curve.done"
