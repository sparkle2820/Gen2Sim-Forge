#!/usr/bin/env bash
# Qualify a static-Pareto selection for one LIBERO asset without changing sources.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACT_ROOT=${ARTIFACT_ROOT:?set ARTIFACT_ROOT}
INPUT=${INPUT:?set INPUT}
SOURCE_MJCF=${SOURCE_MJCF:?set SOURCE_MJCF}
SUITE=${SUITE:?set SUITE}
TASK_ID=${TASK_ID:?set TASK_ID}
RUNTIME_BODY=${RUNTIME_BODY:?set RUNTIME_BODY}
SCALE=${SCALE:-"1 1 1"}
SOURCE_BODY=${SOURCE_BODY:-object}
SELECTION=${SELECTION:-"$ARTIFACT_ROOT/static_pareto.json"}
WAIT_FOR_FILE=${WAIT_FOR_FILE:-}
ASSET_PYTHON=${ASSET_PYTHON:-${ASSET_PYTHON:-python3}}
RUNTIME_PYTHON=${RUNTIME_PYTHON:-${RUNTIME_PYTHON:-python3}}
GPU=${GPU:-0}
POLL_SECONDS=${POLL_SECONDS:-30}
MIN_WORLD_SUCCESS_RATE=${MIN_WORLD_SUCCESS_RATE:-0.875}
TRANSLATION_RADIUS=${TRANSLATION_RADIUS:-0.00075}
RENDER_TOP_K=${RENDER_TOP_K:-3}
MJWARP_COMPATIBILITY=${MJWARP_COMPATIBILITY:-strict}

read -r -a scale_values <<<"$SCALE"
if [[ "${#scale_values[@]}" -ne 3 ]]; then
  echo "SCALE must contain three numbers" >&2
  exit 2
fi
for path_name in INPUT SOURCE_MJCF SELECTION; do
  path=${!path_name}
  if [[ "$path" != /* ]]; then
    path="$ROOT/$path"
    printf -v "$path_name" '%s' "$path"
  fi
  if [[ ! -f "$path" ]]; then
    echo "missing $path_name: $path" >&2
    exit 2
  fi
done
if ! [[ "$GPU" =~ ^[0-9]+$ && "$TASK_ID" =~ ^[0-9]+$ ]]; then
  echo "GPU and TASK_ID must be nonnegative integers" >&2
  exit 2
fi
"$RUNTIME_PYTHON" - "$MIN_WORLD_SUCCESS_RATE" "$TRANSLATION_RADIUS" <<'PY'
import sys
value = float(sys.argv[1])
if not 0.0 <= value <= 1.0:
    raise SystemExit("MIN_WORLD_SUCCESS_RATE must be in [0, 1]")
if float(sys.argv[2]) < 0.0:
    raise SystemExit("TRANSLATION_RADIUS must be nonnegative")
PY

mkdir -p "$ARTIFACT_ROOT/qualification_logs" "$ARTIFACT_ROOT/visual_gate"
exec 9>"$ARTIFACT_ROOT/.selected_qualify.lock"
if ! flock -n 9; then
  echo "another selected qualifier owns $ARTIFACT_ROOT" >&2
  exit 3
fi
if [[ -n "$WAIT_FOR_FILE" ]]; then
  while [[ ! -f "$WAIT_FOR_FILE" ]]; do
    echo "[$(date -Is)] waiting for prerequisite $WAIT_FOR_FILE"
    sleep "$POLL_SECONDS"
  done
fi
while nvidia-smi -i "$GPU" --query-compute-apps=pid \
  --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
  echo "[$(date -Is)] GPU $GPU busy; waiting"
  sleep "$POLL_SECONDS"
done

export MUJOCO_GL=${MUJOCO_GL:-egl}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONPATH="$ROOT/scripts:$ROOT/LIBERO:${PYTHONPATH:-}"
cd "$ROOT"

if [[ ! -s "$ARTIFACT_ROOT/original.bench.log" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" "$RUNTIME_PYTHON" -u scripts/warp_vec_bench.py \
    --suite "$SUITE" --task_id "$TASK_ID" --worlds 1024 --steps 100 \
    --repeats 5 --con 1024 --jac 1600 \
    --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
    >"$ARTIFACT_ROOT/original.bench.log" 2>&1
fi
if [[ ! -s "$ARTIFACT_ROOT/original.expert.log" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" "$RUNTIME_PYTHON" -u \
    scripts/test_warp_torque_osc_libero.py \
    --suite "$SUITE" --task_id "$TASK_ID" --model_seed 0 \
    --device cuda --cuda_graph --worlds 8 --demo_ids 0,1,2,3,4 \
    --min_world_success_rate 0 --skip_reward \
    --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
    >"$ARTIFACT_ROOT/original.expert.log" 2>&1
fi

"$RUNTIME_PYTHON" - \
  "$ARTIFACT_ROOT/original.expert.log" \
  "$ARTIFACT_ROOT/original_semantic_gate.json" \
  "$SUITE" "$TASK_ID" "$MIN_WORLD_SUCCESS_RATE" <<'PY'
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

log_path, output_path = (Path(value) for value in sys.argv[1:3])
suite, task_id, minimum = sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
matches = re.findall(
    r"CPU LIBERO _check_success worlds:\s*(\d+)\s*/\s*(\d+)",
    log_path.read_text(encoding="utf-8", errors="replace"),
)
successes, trials = (int(value) for value in matches[-1]) if matches else (None, None)
rate = successes / trials if successes is not None and trials else None
payload = {
    "format_version": 1,
    "suite": suite,
    "task_id": task_id,
    "success_worlds": successes,
    "world_trials": trials,
    "success_rate": rate,
    "minimum_success_rate": minimum,
    "pass": rate is not None and rate >= minimum,
    "model_seed": 0,
    "source_collision": "original",
    "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
}
temporary = output_path.with_name(output_path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, output_path)
if not payload["pass"]:
    raise SystemExit(4)
PY

CUDA_VISIBLE_DEVICES="$GPU" "$RUNTIME_PYTHON" -u scripts/coacd_pareto_sweep.py \
  --mode evaluate --repo-root "$ROOT" --artifact-root "$ARTIFACT_ROOT" \
  --input "$INPUT" --scale "${scale_values[@]}" \
  --asset-python "$ASSET_PYTHON" --runtime-python "$RUNTIME_PYTHON" \
  --suite "$SUITE" --task-id "$TASK_ID" --bodies "$RUNTIME_BODY" \
  --gpu "$GPU" --demo-ids 0,1,2,3,4 --worlds 8 \
  --mjwarp-compatibility "$MJWARP_COMPATIBILITY" \
  --bench-worlds 1024 --bench-steps 100 --bench-repeats 5 \
  --max-bench-translations 1 --con 1024 --jac 1600 \
  --anchor-translation-z 0 --target-support-from-mjcf "$SOURCE_MJCF" \
  --target-support-body "$SOURCE_BODY" \
  --translation-radius "$TRANSLATION_RADIUS" \
  --min-world-success-rate "$MIN_WORLD_SUCCESS_RATE" \
  --evaluate-selection "$SELECTION" --requalify-cached \
  --repair-best-translations \
  >"$ARTIFACT_ROOT/qualification_logs/evaluate.log" 2>&1

"$ASSET_PYTHON" -u scripts/coacd_pareto_sweep.py \
  --mode report --repo-root "$ROOT" --artifact-root "$ARTIFACT_ROOT" \
  --input "$INPUT" --scale "${scale_values[@]}" \
  --asset-python "$ASSET_PYTHON" --runtime-python "$RUNTIME_PYTHON" \
  --suite "$SUITE" --task-id "$TASK_ID" --bodies "$RUNTIME_BODY" \
  --min-world-success-rate "$MIN_WORLD_SUCCESS_RATE" \
  >"$ARTIFACT_ROOT/qualification_logs/report.log" 2>&1

rank=0
while IFS=$'\t' read -r slug artifact translation_z; do
  rank=$((rank + 1))
  candidate_root="$ARTIFACT_ROOT/visual_gate/rank${rank}_${slug}/candidate"
  render_root="$ARTIFACT_ROOT/visual_gate/rank${rank}_${slug}/render"
  mkdir -p "$(dirname "$candidate_root")"
  if [[ ! -f "$candidate_root/candidate_manifest.json" ]]; then
    "$ASSET_PYTHON" -u scripts/mjcf_coacd_candidate.py \
      --mjcf "$SOURCE_MJCF" --coacd-output "$artifact" \
      --output-root "$candidate_root" --body "$SOURCE_BODY" \
      --translation 0 0 "$translation_z" \
      >"$ARTIFACT_ROOT/qualification_logs/render_rank${rank}.candidate.log" 2>&1
  fi
  candidate_mjcf="$candidate_root/$(basename "$SOURCE_MJCF")"
  if [[ ! -f "$render_root/render_summary.json" ]]; then
    MUJOCO_GL=egl "$ASSET_PYTHON" -u scripts/render_coacd_asset_compare.py \
      --original-mjcf "$SOURCE_MJCF" --candidate-mjcf "$candidate_mjcf" \
      --output-dir "$render_root" \
      >"$ARTIFACT_ROOT/qualification_logs/render_rank${rank}.log" 2>&1
  fi
done < <("$RUNTIME_PYTHON" - "$ARTIFACT_ROOT/pareto.json" \
  "$ARTIFACT_ROOT" "$RENDER_TOP_K" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[2])
for record in json.load(open(sys.argv[1]))["frontier"][: int(sys.argv[3])]:
    dynamic = json.load(open(root / "dynamic" / f"{record['slug']}.json"))
    print(record["slug"], dynamic["artifact"], record["translation_z"], sep="\t")
PY
)

printf 'completed_at=%s\npareto=%s\nrendered=%s\n' "$(date -Is)" \
  "$ARTIFACT_ROOT/pareto.json" "$rank" >"$ARTIFACT_ROOT/qualification.done"
