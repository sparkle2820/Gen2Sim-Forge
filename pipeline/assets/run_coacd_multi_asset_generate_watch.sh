#!/usr/bin/env bash
# Generate identical CoACD hull-cap sweeps for representative LIBERO assets.
# This stage is CPU-only and never edits the source assets.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:?set ARTIFACT_ROOT to a new experiment directory}
ASSET_PYTHON=${ASSET_PYTHON:-${ASSET_PYTHON:-python3}}
RUNTIME_PYTHON=${RUNTIME_PYTHON:-${RUNTIME_PYTHON:-python3}}
MAX_CANDIDATES=${MAX_CANDIDATES:-11}
CPU_AFFINITY=${CPU_AFFINITY:-0-3}
OMP_THREADS=${OMP_THREADS:-4}
CANONICAL_INPUT_ROOT=${CANONICAL_INPUT_ROOT:-${ARTIFACT_ROOT:-$PROJECT_ROOT/mujoco_warp_artifacts}/coacd_all_assets_curve_20260725/inputs}

if ! [[ "$MAX_CANDIDATES" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_CANDIDATES must be a positive integer" >&2
  exit 2
fi
for python in "$ASSET_PYTHON" "$RUNTIME_PYTHON"; do
  if [[ ! -x "$python" ]]; then
    echo "missing Python interpreter: $python" >&2
    exit 2
  fi
done

mkdir -p "$ARTIFACT_ROOT"
exec 9>"$ARTIFACT_ROOT/.multi_asset_generate.lock"
if ! flock -n 9; then
  echo "another multi-asset generator owns $ARTIFACT_ROOT" >&2
  exit 3
fi

# name|visual OBJ|scale xyz|suite|task id|runtime body
assets=(
  "basket|LIBERO/libero/libero/assets/stable_scanned_objects/basket/basket.obj|1|1|1|libero_object|0|basket_1_main"
  "plate|LIBERO/libero/libero/assets/stable_scanned_objects/plate/model.obj|0.5|0.5|0.5|libero_goal|8|plate_1_main"
  "ramekin|LIBERO/libero/libero/assets/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.obj|1|1|1|libero_spatial|0|glazed_rim_porcelain_ramekin_1_main"
  "alphabet_soup|LIBERO/libero/libero/assets/stable_hope_objects/alphabet_soup/textured.obj|0.01|0.01|0.01|libero_object|0|alphabet_soup_1_main"
  "tomato_sauce|LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj|0.01|0.01|0.01|libero_object|5|tomato_sauce_1_main"
  "white_yellow_mug|LIBERO/libero/libero/assets/turbosquid_objects/white_yellow_mug/white_yellow_mug.obj|1|1|1|libero_90|68|white_yellow_mug_1_main"
  "wine_bottle|$CANONICAL_INPUT_ROOT/wine_bottle.obj|1|1|1|libero_goal|2|wine_bottle_1_main"
  "desk_caddy|LIBERO/libero/libero/assets/turbosquid_objects/desk_caddy/desk_caddy.obj|1.5|1.5|1.5|libero_10|5|desk_caddy_1_main"
)

failures=0
for specification in "${assets[@]}"; do
  IFS='|' read -r name input sx sy sz suite task_id body <<<"$specification"
  if [[ "$input" == /* ]]; then
    input_path="$input"
  else
    input_path="$ROOT/$input"
  fi
  output="$ARTIFACT_ROOT/$name"
  if [[ ! -f "$input_path" ]]; then
    echo "[$(date -Is)] missing input for $name: $input_path" >&2
    failures=$((failures + 1))
    continue
  fi
  if [[ -f "$output/generation.done" ]]; then
    echo "[$(date -Is)] keeping completed asset=$name"
    continue
  fi

  echo "[$(date -Is)] generating asset=$name scale=$sx,$sy,$sz"
  if ! "$RUNTIME_PYTHON" -u "$ROOT/scripts/coacd_pareto_sweep.py" \
    --mode generate \
    --repo-root "$ROOT" \
    --artifact-root "$output" \
    --input "$input_path" \
    --scale "$sx" "$sy" "$sz" \
    --asset-python "$ASSET_PYTHON" \
    --runtime-python "$RUNTIME_PYTHON" \
    --suite "$suite" \
    --task-id "$task_id" \
    --bodies "$body" \
    --cpu-affinity "$CPU_AFFINITY" \
    --omp-threads "$OMP_THREADS" \
    --max-candidates "$MAX_CANDIDATES"; then
    echo "[$(date -Is)] generator returned nonzero for asset=$name" >&2
    failures=$((failures + 1))
    continue
  fi

  planned=$("$RUNTIME_PYTHON" -c \
    'import json,sys; print(len(json.load(open(sys.argv[1]))["plan"]))' \
    "$output/plan.json")
  completed=$(find "$output/static" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l)
  if [[ "$completed" -ne "$planned" ]]; then
    printf 'completed=%s\nplanned=%s\nchecked_at=%s\n' \
      "$completed" "$planned" "$(date -Is)" >"$output/generation.incomplete"
    echo "[$(date -Is)] incomplete asset=$name completed=$completed planned=$planned" >&2
    failures=$((failures + 1))
    continue
  fi
  if [[ -f "$output/generation.incomplete" ]]; then
    mv "$output/generation.incomplete" \
      "$output/generation.incomplete.resolved.$(date -u +%Y%m%dT%H%M%SZ)"
  fi
  printf 'asset=%s\ncompleted=%s\ncompleted_at=%s\n' \
    "$name" "$completed" "$(date -Is)" >"$output/generation.done"
done

printf 'assets=%s\nfailures=%s\ncompleted_at=%s\n' \
  "${#assets[@]}" "$failures" "$(date -Is)" >"$ARTIFACT_ROOT/generation.summary"
if [[ "$failures" -ne 0 ]]; then
  exit 1
fi
