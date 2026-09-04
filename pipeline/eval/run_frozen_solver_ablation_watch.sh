#!/usr/bin/env bash
# Repeated frozen MJWarp quality/throughput sweep over solver settings.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FLOW_ROOT=${FLOW_ROOT:-"$(cd "$ROOT/.." && pwd)/flow_matching"}
CHECKPOINT=${CHECKPOINT:-"$FLOW_ROOT/checkpoints/libero/unet_qwen/cp-qwen_lora-800.pth"}
PYTHON=${PYTHON:-${RUNTIME_PYTHON:-python3}}
RUN_ROOT=${RUN_ROOT:?set RUN_ROOT}
GPU=${GPU:-0}
REPEATS=${REPEATS:-3}
NUM_WORLDS=${NUM_WORLDS:-50}
SOLVER_CONFIGS=${SOLVER_CONFIGS:-20:4,50:4,100:4,50:10,100:10}
WAIT_FOR_FILE=${WAIT_FOR_FILE:-}
POLL_SECONDS=${POLL_SECONDS:-30}
RUN_TRAJECTORY_DIAGNOSTIC=${RUN_TRAJECTORY_DIAGNOSTIC:-1}

if ! [[ "$GPU" =~ ^[0-9]+$ && "$REPEATS" =~ ^[1-9][0-9]*$ && "$NUM_WORLDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU, REPEATS, and NUM_WORLDS are invalid" >&2
  exit 2
fi
if [[ "$RUN_TRAJECTORY_DIAGNOSTIC" != 0 && "$RUN_TRAJECTORY_DIAGNOSTIC" != 1 ]]; then
  echo "RUN_TRAJECTORY_DIAGNOSTIC must be 0 or 1" >&2
  exit 2
fi
mkdir -p "$RUN_ROOT" "$ROOT/locks"
exec 9>"$ROOT/locks/frozen_solver_ablation_gpu${GPU}.lock"
if ! flock -n 9; then
  echo "another frozen solver ablation owns GPU $GPU" >&2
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

if [[ "$RUN_TRAJECTORY_DIAGNOSTIC" == 1 && ! -s "$RUN_ROOT/trajectory_demo0.json" ]]; then
  echo "[$(date -Is)] paired CPU/MJWarp substep trajectory diagnostic"
  "$PYTHON" -u scripts/diagnose_cpu_mjwarp_trajectory.py \
    --suite libero_spatial --task_id 0 --demo_id 0 --device cuda \
    --matrix_damping 0 --nullspace_reference cpu_robosuite \
    --cpu_controller_cache refreshed --initial_pose_reference current_state \
    --output "$RUN_ROOT/trajectory_demo0.json" \
    >"$RUN_ROOT/trajectory_demo0.log" 2>&1
fi

IFS=',' read -r -a configs <<<"$SOLVER_CONFIGS"
for config in "${configs[@]}"; do
  IFS=':' read -r iterations line_search <<<"$config"
  if ! [[ "$iterations" =~ ^[1-9][0-9]*$ && "$line_search" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid SOLVER_CONFIGS item: $config" >&2
    exit 2
  fi
  for ((repeat = 0; repeat < REPEATS; repeat++)); do
    stem="iter${iterations}_ls${line_search}_n${NUM_WORLDS}_rep${repeat}"
    output="$RUN_ROOT/$stem.json"
    log="$RUN_ROOT/$stem.log"
    if [[ -s "$output" ]]; then
      echo "[$(date -Is)] keeping $output"
      continue
    fi
    echo "[$(date -Is)] frozen solver run $stem"
    "$PYTHON" -u scripts/flow_mjwarp_frozen_eval.py \
      --flow_root "$FLOW_ROOT" --checkpoint "$CHECKPOINT" \
      --expected_source_epoch 800 --suite libero_spatial --task_id 0 \
      --num_worlds "$NUM_WORLDS" --settle_steps 10 --max_episode_steps 220 \
      --action_horizon 8 --inference_steps 16 --seed 0 --model_seed 0 \
      --flow_dtype bfloat16 \
      --osc_matrix_damping 0 --nullspace_reference cpu_robosuite \
      --initial_pose_reference cpu_robosuite \
      --official_check_interval 1 \
      --solver_iterations "$iterations" --ls_iterations "$line_search" \
      --mjwarp_compatibility strict --cuda_graph --output "$output" \
      >"$log" 2>&1
  done
done

"$PYTHON" -u scripts/summarize_frozen_runs.py \
  --inputs "$RUN_ROOT"/'iter*_ls*_n*_rep*.json' \
  --output "$RUN_ROOT/summary.json" >"$RUN_ROOT/summary.log" 2>&1
printf 'completed_at=%s\nsummary=%s\n' "$(date -Is)" "$RUN_ROOT/summary.json" \
  >"$RUN_ROOT/ablation.done"
