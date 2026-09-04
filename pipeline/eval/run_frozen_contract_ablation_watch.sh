#!/usr/bin/env bash
# Isolate frozen-eval initialization and MJWarp collision compatibility contracts.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FLOW_ROOT=${FLOW_ROOT:-"$(cd "$ROOT/.." && pwd)/flow_matching"}
CHECKPOINT=${CHECKPOINT:-"$FLOW_ROOT/checkpoints/libero/unet_qwen/cp-qwen_lora-800.pth"}
PYTHON=${PYTHON:-${RUNTIME_PYTHON:-python3}}
RUN_ROOT=${RUN_ROOT:?set RUN_ROOT}
WAIT_FOR_FILE=${WAIT_FOR_FILE:-}
GPU=${GPU:-0}
NUM_WORLDS=${NUM_WORLDS:-50}
MODEL_SEED=${MODEL_SEED:-0}
POLL_SECONDS=${POLL_SECONDS:-30}

if ! [[ "$GPU" =~ ^[0-9]+$ && "$NUM_WORLDS" =~ ^[1-9][0-9]*$ \
  && "$MODEL_SEED" =~ ^[0-9]+$ ]]; then
  echo "GPU, NUM_WORLDS, or MODEL_SEED is invalid" >&2
  exit 2
fi
mkdir -p "$RUN_ROOT" "$ROOT/locks"
exec 9>"$ROOT/locks/frozen_contract_ablation_gpu${GPU}.lock"
if ! flock -n 9; then
  echo "another frozen contract ablation owns GPU $GPU" >&2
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

export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONPATH="$ROOT/scripts:$ROOT/LIBERO:${PYTHONPATH:-}"
cd "$ROOT"

run_diagnostic() {
  local name=$1
  local compatibility=$2
  local output="$RUN_ROOT/$name.json"
  if [[ -s "$output" ]]; then
    return
  fi
  "$PYTHON" -u scripts/diagnose_cpu_mjwarp_trajectory.py \
    --suite libero_spatial --task_id 0 --demo_id 0 --control_steps 1 \
    --device cuda --matrix_damping 0 --nullspace_reference cpu_robosuite \
    --initial_pose_reference cpu_robosuite \
    --cpu_controller_cache official_stale \
    --model_seed "$MODEL_SEED" \
    --mjwarp_compatibility "$compatibility" --output "$output" \
    >"$RUN_ROOT/$name.log" 2>&1
}

run_case() {
  local name=$1
  local initial_pose=$2
  local nullspace=$3
  local compatibility=$4
  local output="$RUN_ROOT/$name.json"
  if [[ -s "$output" ]]; then
    echo "[$(date -Is)] keeping $output"
    return
  fi
  echo "[$(date -Is)] frozen contract case=$name"
  "$PYTHON" -u scripts/flow_mjwarp_frozen_eval.py \
    --flow_root "$FLOW_ROOT" --checkpoint "$CHECKPOINT" \
    --expected_source_epoch 800 --suite libero_spatial --task_id 0 \
    --num_worlds "$NUM_WORLDS" --settle_steps 10 --max_episode_steps 220 \
    --action_horizon 8 --inference_steps 16 --seed 0 \
    --model_seed "$MODEL_SEED" \
    --flow_dtype bfloat16 --osc_matrix_damping 0 \
    --initial_pose_reference "$initial_pose" \
    --nullspace_reference "$nullspace" --official_check_interval 1 \
    --solver_iterations 20 --ls_iterations 4 \
    --mjwarp_compatibility "$compatibility" --cuda_graph --output "$output" \
    >"$RUN_ROOT/$name.log" 2>&1
}

run_diagnostic trajectory_strict_step1 strict
run_diagnostic trajectory_no_ccd_step1 disable_multiccd_nativeccd
run_case strict_official_pose_cpu_nullspace cpu_robosuite cpu_robosuite strict
run_case strict_current_pose_cpu_nullspace current_state cpu_robosuite strict
run_case strict_official_pose_current_nullspace cpu_robosuite current_state strict
run_case no_ccd_official_pose_cpu_nullspace_rep0 cpu_robosuite cpu_robosuite \
  disable_multiccd_nativeccd
run_case no_ccd_official_pose_cpu_nullspace_rep1 cpu_robosuite cpu_robosuite \
  disable_multiccd_nativeccd
run_case no_ccd_official_pose_cpu_nullspace_rep2 cpu_robosuite cpu_robosuite \
  disable_multiccd_nativeccd

"$PYTHON" - "$RUN_ROOT" "$MODEL_SEED" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
model_seed = int(sys.argv[2])
records = []
case_names = (
    "strict_official_pose_cpu_nullspace",
    "strict_current_pose_cpu_nullspace",
    "strict_official_pose_current_nullspace",
    "no_ccd_official_pose_cpu_nullspace_rep0",
    "no_ccd_official_pose_cpu_nullspace_rep1",
    "no_ccd_official_pose_cpu_nullspace_rep2",
)
for name in case_names:
    path = root / f"{name}.json"
    data = json.loads(path.read_text())
    records.append(
        {
            "case": name,
            "official_successes": data["official_successes"],
            "official_trials": data["official_trials"],
            "official_success_rate": data["official_success_rate"],
            "initial_pose_reference": data["initial_pose_reference"],
            "nullspace_reference": data["nullspace_reference"],
            "mjwarp_compatibility": data["mjwarp_compatibility"],
            "gpu_rollout_path_seconds": data["gpu_rollout_path_seconds"],
            "allocated_control_world_steps_per_second": data[
                "allocated_control_world_steps_per_second"
            ],
            "end_to_end_allocated_control_world_steps_per_second": data[
                "end_to_end_allocated_control_world_steps_per_second"
            ],
            "source_checkpoint_sha256": data["source_checkpoint_sha256"],
            "model_xml_sha256": data["model_xml_sha256"],
        },
    )
trajectories = []
for name in ("trajectory_strict_step1", "trajectory_no_ccd_step1"):
    data = json.loads((root / f"{name}.json").read_text())
    first = data["records"][0]
    trajectories.append(
        {
            "case": name,
            "mjwarp_compatibility": data["mjwarp_compatibility"],
            "first_substep_cpu_ncon": first["cpu_ncon"],
            "first_substep_mjwarp_ncon": first["mjwarp_ncon"],
            "first_substep_ctrl_max_abs": first["ctrl_max_abs"],
            "first_substep_qpos_max_abs": first["qpos_max_abs"],
            "final_qpos_max_abs": data["final_qpos_max_abs"],
        }
    )
payload = {
    "format_version": 1,
    "model_seed": model_seed,
    "cases": records,
    "trajectories": trajectories,
}
temporary = root / "comparison.json.tmp"
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, root / "comparison.json")
PY

printf 'completed_at=%s\ncomparison=%s\n' "$(date -Is)" \
  "$RUN_ROOT/comparison.json" >"$RUN_ROOT/contract_ablation.done"
