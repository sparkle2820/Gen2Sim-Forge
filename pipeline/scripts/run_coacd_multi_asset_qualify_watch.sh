#!/usr/bin/env bash
# Qualify generated CoACD candidates with LIBERO semantics, MJWarp speed, and renders.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:?set ARTIFACT_ROOT to the generation root}
ASSET_PYTHON=${ASSET_PYTHON:-${ASSET_PYTHON:-python3}}
RUNTIME_PYTHON=${RUNTIME_PYTHON:-${RUNTIME_PYTHON:-python3}}
GPU=${GPU:-0}
POLL_SECONDS=${POLL_SECONDS:-30}
MIN_WORLD_SUCCESS_RATE=${MIN_WORLD_SUCCESS_RATE:-0.875}
RENDER_TOP_K=${RENDER_TOP_K:-3}
MJWARP_COMPATIBILITY=${MJWARP_COMPATIBILITY:-strict}
CANONICAL_INPUT_ROOT=${CANONICAL_INPUT_ROOT:-${ARTIFACT_ROOT:-$PROJECT_ROOT/mujoco_warp_artifacts}/coacd_all_assets_curve_20260725/inputs}

if ! [[ "$GPU" =~ ^[0-9]+$ && "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU must be nonnegative and POLL_SECONDS must be positive" >&2
  exit 2
fi
if ! [[ "$RENDER_TOP_K" =~ ^[1-9][0-9]*$ ]]; then
  echo "RENDER_TOP_K must be a positive integer" >&2
  exit 2
fi
"$RUNTIME_PYTHON" - "$MIN_WORLD_SUCCESS_RATE" <<'PY'
import sys
value = float(sys.argv[1])
if not 0.0 <= value <= 1.0:
    raise SystemExit("MIN_WORLD_SUCCESS_RATE must be in [0, 1]")
PY

mkdir -p "$ARTIFACT_ROOT"
exec 9>"$ARTIFACT_ROOT/.multi_asset_qualify.lock"
if ! flock -n 9; then
  echo "another multi-asset qualifier owns $ARTIFACT_ROOT" >&2
  exit 3
fi

# name|visual OBJ|scale xyz|source MJCF|suite|task id|runtime body
assets=(
  "basket|LIBERO/libero/libero/assets/stable_scanned_objects/basket/basket.obj|1|1|1|LIBERO/libero/libero/assets/stable_scanned_objects/basket/basket.xml|libero_object|0|basket_1_main"
  "plate|LIBERO/libero/libero/assets/stable_scanned_objects/plate/model.obj|0.5|0.5|0.5|LIBERO/libero/libero/assets/stable_scanned_objects/plate/plate.xml|libero_goal|8|plate_1_main"
  "ramekin|LIBERO/libero/libero/assets/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.obj|1|1|1|LIBERO/libero/libero/assets/stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml|libero_spatial|0|glazed_rim_porcelain_ramekin_1_main"
  "alphabet_soup|LIBERO/libero/libero/assets/stable_hope_objects/alphabet_soup/textured.obj|0.01|0.01|0.01|LIBERO/libero/libero/assets/stable_hope_objects/alphabet_soup/alphabet_soup.xml|libero_object|0|alphabet_soup_1_main"
  "tomato_sauce|LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj|0.01|0.01|0.01|LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/tomato_sauce.xml|libero_object|5|tomato_sauce_1_main"
  "white_yellow_mug|LIBERO/libero/libero/assets/turbosquid_objects/white_yellow_mug/white_yellow_mug.obj|1|1|1|LIBERO/libero/libero/assets/turbosquid_objects/white_yellow_mug/white_yellow_mug.xml|libero_90|68|white_yellow_mug_1_main"
  "wine_bottle|$CANONICAL_INPUT_ROOT/wine_bottle.obj|1|1|1|LIBERO/libero/libero/assets/turbosquid_objects/wine_bottle/wine_bottle.xml|libero_goal|2|wine_bottle_1_main"
  "desk_caddy|LIBERO/libero/libero/assets/turbosquid_objects/desk_caddy/desk_caddy.obj|1.5|1.5|1.5|LIBERO/libero/libero/assets/turbosquid_objects/desk_caddy/desk_caddy.xml|libero_90|74|desk_caddy_1_main"
)

wait_for_gpu() {
  while nvidia-smi -i "$GPU" --query-compute-apps=pid \
    --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
    echo "[$(date -Is)] GPU $GPU busy; waiting"
    sleep "$POLL_SECONDS"
  done
}

export MUJOCO_GL=${MUJOCO_GL:-egl}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONPATH="$ROOT/scripts:$ROOT/LIBERO:${PYTHONPATH:-}"
cd "$ROOT"

for specification in "${assets[@]}"; do
  IFS='|' read -r name input sx sy sz source_mjcf suite task_id body <<<"$specification"
  asset_root="$ARTIFACT_ROOT/$name"
  if [[ "$input" == /* ]]; then
    input_path="$input"
  else
    input_path="$ROOT/$input"
  fi
  if [[ "$source_mjcf" == /* ]]; then
    source_path="$source_mjcf"
  else
    source_path="$ROOT/$source_mjcf"
  fi
  while [[ ! -f "$asset_root/generation.done" ]]; do
    if [[ -f "$ARTIFACT_ROOT/generation.summary" ]] && \
       grep -q '^failures=[1-9]' "$ARTIFACT_ROOT/generation.summary"; then
      echo "[$(date -Is)] generation finished with failures before asset=$name" >&2
      exit 1
    fi
    echo "[$(date -Is)] waiting for generated candidates asset=$name"
    sleep "$POLL_SECONDS"
  done
  if [[ -f "$asset_root/qualification.done" ]]; then
    echo "[$(date -Is)] keeping completed qualification asset=$name"
    continue
  fi
  mkdir -p "$asset_root/qualification_logs" "$asset_root/visual_gate"

  wait_for_gpu
  if [[ ! -s "$asset_root/original.bench.log" ]]; then
    echo "[$(date -Is)] original throughput baseline asset=$name"
    CUDA_VISIBLE_DEVICES="$GPU" "$RUNTIME_PYTHON" -u scripts/warp_vec_bench.py \
      --suite "$suite" --task_id "$task_id" \
      --worlds 1024 --steps 100 --repeats 5 --con 1024 --jac 1600 \
      --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
      >"$asset_root/original.bench.log" 2>&1
  fi
  if [[ ! -s "$asset_root/original.expert.log" ]]; then
    echo "[$(date -Is)] original expert baseline asset=$name"
    set +e
    CUDA_VISIBLE_DEVICES="$GPU" "$RUNTIME_PYTHON" -u \
      scripts/test_warp_torque_osc_libero.py \
      --suite "$suite" --task_id "$task_id" --device cuda --cuda_graph \
      --worlds 8 --demo_ids 0,1,2,3,4 \
      --min_world_success_rate "$MIN_WORLD_SUCCESS_RATE" \
      --skip_reward \
      --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
      >"$asset_root/original.expert.log" 2>&1
    expert_code=$?
    set -e
    printf 'returncode=%s\ncompleted_at=%s\n' "$expert_code" "$(date -Is)" \
      >"$asset_root/original.expert.status"
  fi

  if ! "$RUNTIME_PYTHON" - \
    "$asset_root/original.expert.log" \
    "$asset_root/original_semantic_gate.json" \
    "$name" "$suite" "$task_id" "$MIN_WORLD_SUCCESS_RATE" <<'PY'
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
asset, suite, task_id = sys.argv[3:6]
minimum_rate = float(sys.argv[6])
matches = re.findall(
    r"CPU LIBERO _check_success worlds:\s*(\d+)\s*/\s*(\d+)",
    log_path.read_text(encoding="utf-8", errors="replace"),
)
successes, trials = (int(value) for value in matches[-1]) if matches else (None, None)
rate = successes / trials if successes is not None and trials else None
passed = rate is not None and rate >= minimum_rate
payload = {
    "format_version": 1,
    "asset": asset,
    "suite": suite,
    "task_id": int(task_id),
    "success_worlds": successes,
    "world_trials": trials,
    "success_rate": rate,
    "minimum_success_rate": minimum_rate,
    "pass": passed,
    "source_collision": "original",
    "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
}
temporary = output_path.with_name(output_path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
raise SystemExit(0 if passed else 4)
PY
  then
    echo "[$(date -Is)] original semantic gate failed asset=$name; choose a valid official task" >&2
    exit 4
  fi

  echo "[$(date -Is)] dynamic qualification asset=$name"
  "$RUNTIME_PYTHON" -u scripts/coacd_pareto_sweep.py \
    --mode evaluate \
    --repo-root "$ROOT" \
    --artifact-root "$asset_root" \
    --input "$input_path" \
    --scale "$sx" "$sy" "$sz" \
    --asset-python "$ASSET_PYTHON" \
    --runtime-python "$RUNTIME_PYTHON" \
    --suite "$suite" --task-id "$task_id" --bodies "$body" \
    --gpu "$GPU" --demo-ids 0,1,2,3,4 --worlds 8 \
    --mjwarp-compatibility "$MJWARP_COMPATIBILITY" \
    --bench-worlds 1024 --bench-steps 100 --bench-repeats 5 \
    --max-bench-translations 1 \
    --con 1024 --jac 1600 \
    --anchor-translation-z 0 \
    --target-support-from-mjcf "$source_path" \
    --target-support-body object --translation-radius 0.00075 \
    --min-world-success-rate "$MIN_WORLD_SUCCESS_RATE" \
    --requalify-cached \
    --repair-best-translations \
    >"$asset_root/qualification_logs/evaluate.log" 2>&1

  "$ASSET_PYTHON" -u scripts/coacd_pareto_sweep.py \
    --mode report \
    --repo-root "$ROOT" \
    --artifact-root "$asset_root" \
    --input "$input_path" \
    --scale "$sx" "$sy" "$sz" \
    --asset-python "$ASSET_PYTHON" \
    --runtime-python "$RUNTIME_PYTHON" \
    --suite "$suite" --task-id "$task_id" --bodies "$body" \
    --min-world-success-rate "$MIN_WORLD_SUCCESS_RATE" \
    >"$asset_root/qualification_logs/report.log" 2>&1

  frontier_count=$("$RUNTIME_PYTHON" -c \
    'import json,sys; print(len(json.load(open(sys.argv[1]))["frontier"]))' \
    "$asset_root/pareto.json")
  if [[ "$frontier_count" -eq 0 ]]; then
    printf 'asset=%s\nreason=no_eligible_candidate\ncompleted_at=%s\n' \
      "$name" "$(date -Is)" >"$asset_root/qualification.done"
    continue
  fi

  rank=0
  while IFS=$'\t' read -r slug translation_z throughput; do
    rank=$((rank + 1))
    candidate_root="$asset_root/visual_gate/rank${rank}_${slug}/candidate"
    render_root="$asset_root/visual_gate/rank${rank}_${slug}/render"
    if [[ ! -f "$candidate_root/candidate_manifest.json" ]]; then
      "$ASSET_PYTHON" -u scripts/mjcf_coacd_candidate.py \
        --mjcf "$source_path" \
        --coacd-output "$asset_root/coacd/$slug" \
        --output-root "$candidate_root" --body object \
        --translation 0 0 "$translation_z" \
        >"$asset_root/qualification_logs/render_rank${rank}.candidate.log" 2>&1
    fi
    if [[ ! -f "$render_root/render_summary.json" ]]; then
      candidate_mjcf="$candidate_root/$(basename "$source_path")"
      MUJOCO_GL=egl "$ASSET_PYTHON" -u scripts/render_coacd_asset_compare.py \
        --original-mjcf "$source_path" --candidate-mjcf "$candidate_mjcf" \
        --output-dir "$render_root" \
        >"$asset_root/qualification_logs/render_rank${rank}.log" 2>&1
    fi
    printf 'slug=%s\ntranslation_z=%s\nthroughput=%s\n' \
      "$slug" "$translation_z" "$throughput" \
      >"$asset_root/visual_gate/rank${rank}_${slug}/candidate_selection"
  done < <("$RUNTIME_PYTHON" - "$asset_root/pareto.json" "$RENDER_TOP_K" <<'PY'
import json
import sys
records = json.load(open(sys.argv[1]))["frontier"][: int(sys.argv[2])]
for record in records:
    print(record["slug"], record["translation_z"], record["throughput"], sep="\t")
PY
  )

  printf 'asset=%s\nfrontier=%s\nrendered=%s\ncompleted_at=%s\n' \
    "$name" "$frontier_count" "$rank" "$(date -Is)" \
    >"$asset_root/qualification.done"
done

"$RUNTIME_PYTHON" - "$ARTIFACT_ROOT" <<'PY'
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
assets = []
for done in sorted(root.glob("*/qualification.done")):
    asset_root = done.parent
    record = {"asset": asset_root.name, "qualification_done": str(done)}
    pareto_path = asset_root / "pareto.json"
    if pareto_path.is_file():
        record["pareto"] = json.loads(pareto_path.read_text())
    baseline_path = asset_root / "original.bench.log"
    rates = []
    if baseline_path.is_file():
        for line in baseline_path.read_text(errors="replace").splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit():
                try:
                    rates.append(float(fields[2].replace(",", "")))
                except ValueError:
                    pass
    record["original_bare_env_steps_per_second"] = rates[-1] if rates else None
    match = None
    expert_path = asset_root / "original.expert.log"
    if expert_path.is_file():
        matches = re.findall(
            r"CPU LIBERO _check_success worlds:\s*(\d+)\s*/\s*(\d+)",
            expert_path.read_text(errors="replace"),
        )
        if matches:
            match = [int(value) for value in matches[-1]]
    record["original_expert_worlds"] = match
    record["renders"] = [
        json.loads(path.read_text())
        for path in sorted(asset_root.glob("visual_gate/*/render/render_summary.json"))
    ]
    assets.append(record)
payload = {"format_version": 1, "assets": assets}
temporary = root / "qualification_summary.json.tmp"
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(root / "qualification_summary.json")
PY

printf 'assets=%s\ncompleted_at=%s\nsummary=%s\n' \
  "${#assets[@]}" "$(date -Is)" "$ARTIFACT_ROOT/qualification_summary.json" \
  >"$ARTIFACT_ROOT/qualification.done"
