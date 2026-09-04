#!/usr/bin/env bash
# Generate a broad, resumable CoACD search for varied LIBERO object classes.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:?set ARTIFACT_ROOT}
ASSET_PYTHON=${ASSET_PYTHON:-${ASSET_PYTHON:-python3}}
SEARCH_PROFILE=${SEARCH_PROFILE:-expanded}
CPU_AFFINITY=${CPU_AFFINITY:-0-3}
OMP_THREADS=${OMP_THREADS:-4}
NICE=${NICE:-15}
ASSETS=${ASSETS:-all}
CANONICAL_INPUT_ROOT=${CANONICAL_INPUT_ROOT:-${ARTIFACT_ROOT:-$PROJECT_ROOT/mujoco_warp_artifacts}/coacd_all_assets_curve_20260725/inputs}

# name|visual source|scale xyz
assets=(
  "basket|LIBERO/libero/libero/assets/stable_scanned_objects/basket/basket.obj|1|1|1"
  "plate|LIBERO/libero/libero/assets/stable_scanned_objects/plate/model.obj|0.5|0.5|0.5"
  "ramekin|LIBERO/libero/libero/assets/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.obj|1|1|1"
  "alphabet_soup|LIBERO/libero/libero/assets/stable_hope_objects/alphabet_soup/textured.obj|0.01|0.01|0.01"
  "tomato_sauce|LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj|0.01|0.01|0.01"
  "white_yellow_mug|LIBERO/libero/libero/assets/turbosquid_objects/white_yellow_mug/white_yellow_mug.obj|1|1|1"
  "wine_bottle|$CANONICAL_INPUT_ROOT/wine_bottle.obj|1|1|1"
  "desk_caddy|LIBERO/libero/libero/assets/turbosquid_objects/desk_caddy/desk_caddy.obj|1.5|1.5|1.5"
  "orange_juice|LIBERO/libero/libero/assets/stable_hope_objects/orange_juice/textured.obj|0.0075|0.0075|0.0075"
  "salad_dressing|LIBERO/libero/libero/assets/stable_hope_objects/salad_dressing/textured.obj|0.01|0.01|0.01"
  "chocolate_pudding|LIBERO/libero/libero/assets/stable_hope_objects/chocolate_pudding/textured.obj|0.01|0.01|0.01"
  "cream_cheese|LIBERO/libero/libero/assets/stable_hope_objects/cream_cheese/cream_cheese.obj|0.008|0.008|0.008"
  "bbq_sauce|LIBERO/libero/libero/assets/stable_hope_objects/bbq_sauce/bbq_sauce.obj|0.0077|0.0077|0.0077"
  "ketchup|LIBERO/libero/libero/assets/stable_hope_objects/ketchup/textured.obj|0.01|0.01|0.01"
  "milk|LIBERO/libero/libero/assets/stable_hope_objects/milk/textured.obj|0.0075|0.0075|0.0075"
  "butter|LIBERO/libero/libero/assets/stable_hope_objects/butter/butter.obj|0.0075|0.0075|0.0075"
  "black_book|LIBERO/libero/libero/assets/turbosquid_objects/black_book/black_book.obj|0.4|0.4|0.4"
  "yellow_book|LIBERO/libero/libero/assets/turbosquid_objects/yellow_book/yellow_book.obj|0.4|0.4|0.4"
  "red_bowl|LIBERO/libero/libero/assets/stable_scanned_objects/red_bowl/model.obj|0.5|0.5|0.5"
  "white_bowl|LIBERO/libero/libero/assets/stable_scanned_objects/white_bowl/model.obj|0.5|0.5|0.5"
  "chefmate_8_frypan|LIBERO/libero/libero/assets/stable_scanned_objects/chefmate_8_frypan/chefmate_8_frypan.obj|1|1|1"
  "porcelain_mug|LIBERO/libero/libero/assets/turbosquid_objects/porcelain_mug/porcelain_mug.obj|1|1|1"
  "red_coffee_mug|LIBERO/libero/libero/assets/turbosquid_objects/red_coffee_mug/red_coffee_mug.obj|1|1|1"
  "moka_pot|$CANONICAL_INPUT_ROOT/moka_pot.obj|1|1|1"
  "simple_rack|$CANONICAL_INPUT_ROOT/simple_rack.obj|1|1|1"
  "wooden_tray|LIBERO/libero/libero/assets/turbosquid_objects/wooden_tray/wooden_tray.obj|0.5|0.5|0.5"
)

wanted() {
  local name=$1
  [[ "$ASSETS" == all ]] && return 0
  [[ ",$ASSETS," == *",$name,"* ]]
}

mkdir -p "$ARTIFACT_ROOT"
exec 9>"$ARTIFACT_ROOT/.expanded_generation.lock"
if ! flock -n 9; then
  echo "another expanded generator owns $ARTIFACT_ROOT" >&2
  exit 3
fi

export OMP_NUM_THREADS="$OMP_THREADS"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd "$ROOT"

completed=0
failed=0
for specification in "${assets[@]}"; do
  IFS='|' read -r name input sx sy sz <<<"$specification"
  wanted "$name" || continue
  asset_root="$ARTIFACT_ROOT/$name"
  if [[ "$input" == /* ]]; then
    input_path="$input"
  else
    input_path="$ROOT/$input"
  fi
  if [[ ! -f "$input_path" ]]; then
    echo "missing canonical input asset=$name path=$input_path" >&2
    failed=$((failed + 1))
    continue
  fi
  mkdir -p "$asset_root"
  if [[ -f "$asset_root/generation.done" ]]; then
    echo "[$(date -Is)] keeping completed expanded generation asset=$name"
    completed=$((completed + 1))
    continue
  fi
  echo "[$(date -Is)] expanded generation asset=$name profile=$SEARCH_PROFILE"
  set +e
  "$ASSET_PYTHON" -u scripts/coacd_pareto_sweep.py \
    --mode generate --search-profile "$SEARCH_PROFILE" \
    --repo-root "$ROOT" --artifact-root "$asset_root" \
    --input "$input_path" --scale "$sx" "$sy" "$sz" \
    --asset-python "$ASSET_PYTHON" \
    --runtime-python ${RUNTIME_PYTHON:-python3} \
    --suite libero_spatial --task-id 0 --bodies unused_generation_body \
    --cpu-affinity "$CPU_AFFINITY" --omp-threads "$OMP_THREADS" --nice "$NICE" \
    >"$asset_root/generation.log" 2>&1
  code=$?
  set -e
  static_count=$(find "$asset_root/static" -maxdepth 1 -type f -name '*.json' 2>/dev/null | wc -l)
  planned=$("$ASSET_PYTHON" -c \
    'import json,sys; print(len(json.load(open(sys.argv[1]))["plan"]))' \
    "$asset_root/plan.json")
  if [[ "$code" -eq 0 && "$static_count" -eq "$planned" ]]; then
    printf 'asset=%s\nprofile=%s\nstatic=%s\ncompleted_at=%s\n' \
      "$name" "$SEARCH_PROFILE" "$static_count" "$(date -Is)" \
      >"$asset_root/generation.done"
    completed=$((completed + 1))
  else
    printf 'asset=%s\nreturncode=%s\nstatic=%s\nplanned=%s\nat=%s\n' \
      "$name" "$code" "$static_count" "$planned" "$(date -Is)" \
      >"$asset_root/generation.incomplete"
    failed=$((failed + 1))
  fi
done

printf 'completed=%s\nfailed=%s\ncompleted_at=%s\n' \
  "$completed" "$failed" "$(date -Is)" >"$ARTIFACT_ROOT/generation.summary"
[[ "$failed" -eq 0 ]]
