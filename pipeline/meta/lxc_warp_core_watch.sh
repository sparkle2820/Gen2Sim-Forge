#!/usr/bin/env bash
set -uo pipefail

ROOT=${PROJECT_ROOT:-$HOME/openvla-oft}
GPU=${GPU:-0}
WAIT_FOR_QWEN_EVAL=${WAIT_FOR_QWEN_EVAL:-1}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
CON=${CON:-128}
JAC=${JAC:-512}
POSITION_DELTA_SCALE=${POSITION_DELTA_SCALE:-0.05}
INIT_LOGSTD=${INIT_LOGSTD:--1.0}
RESUME=${RESUME:-}
RUN_TAG=${RUN_TAG:-spatial_t0_core_20260714}
RUN_DIR="$ROOT/runs_warp_ppo/$RUN_TAG"
WATCH_LOG="$ROOT/runs_warp_ppo/$RUN_TAG.watch.log"
BENCH_LOG="$ROOT/runs_warp_ppo/$RUN_TAG.bench.log"
SMOKE_DIR="$ROOT/runs_warp_ppo/${RUN_TAG}_smoke"
SMOKE_LOG="$ROOT/runs_warp_ppo/$RUN_TAG.smoke.log"
BUDGET_DIR="$ROOT/runs_warp_ppo/${RUN_TAG}_budget_smoke"
BUDGET_LOG="$ROOT/runs_warp_ppo/$RUN_TAG.budget_smoke.log"
TRAIN_LOG="$ROOT/runs_warp_ppo/$RUN_TAG.log"

mkdir -p "$ROOT/runs_warp_ppo"
exec >>"$WATCH_LOG" 2>&1

echo "[$(date -Is)] runner started on physical GPU $GPU"
if [[ "$WAIT_FOR_QWEN_EVAL" == 1 ]]; then
  echo "[$(date -Is)] waiting for Qwen cp100 evaluation"
  while pgrep -f 'flow_libero_unet_qwen.py.*--eval_cp.*cp-qwen_lora-100.pth' >/dev/null; do
    sleep 30
  done
fi

while :; do
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 512 )); then
    break
  fi
  echo "[$(date -Is)] GPU $GPU still uses ${used:-unknown} MiB; waiting"
  sleep 30
done

if pgrep -f 'wan_va_server|lxc_lingbot|libero_client.py' >/dev/null; then
  echo "[$(date -Is)] refusing to start: LingBot process detected"
  exit 1
fi

source ${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
conda activate openvla-oft
export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=osmesa
export PYTHONPATH=${MUJOCO_WARP_ROOT:-$HOME/sim/mujoco_warp}:${PYTHONPATH:-}
cd "$ROOT"

if [[ "$SKIP_PREFLIGHT" != 1 ]]; then
  echo "[$(date -Is)] running controlled CPU-vs-Warp fidelity gate"
  python -u scripts/warp_vec_bench.py \
    --suite libero_spatial --task_id 0 --worlds 1 --steps 20 \
    --position_control --verify_cpu --verify_controlled \
    --con 1024 --jac 1600 >"$BENCH_LOG" 2>&1 || {
      echo "[$(date -Is)] fidelity gate failed; see $BENCH_LOG"
      exit 1
    }

echo "[$(date -Is)] running 3090 PPO smoke"
  python -u scripts/warp_ppo.py \
    --suite libero_spatial --task_id 0 --num_worlds 64 --rollout_len 4 \
    --max_episode_steps 6 --iters 2 --epochs 1 --minibatches 1 \
    --control_freq 20 --device cuda --simplify --position_control --reach 1.0 \
    --position_delta_scale "$POSITION_DELTA_SCALE" --init_logstd "$INIT_LOGSTD" \
    --con "$CON" --jac "$JAC" --save "$SMOKE_DIR" --save_every 1 >"$SMOKE_LOG" 2>&1 || {
      echo "[$(date -Is)] PPO smoke failed; see $SMOKE_LOG"
      exit 1
    }

  SMOKE_DIR="$SMOKE_DIR" python - <<'PY' || {
import json
import os
from pathlib import Path

p = Path(os.environ['SMOKE_DIR']) / 'metrics.jsonl'
rows = [json.loads(line) for line in p.read_text().splitlines()]
assert [row['iter'] for row in rows] == [0, 1], rows
assert all(row['completed_episodes'] >= 0 for row in rows)
print('smoke metrics verified')
PY
  echo "[$(date -Is)] PPO smoke metrics validation failed"
  exit 1
  }

echo "[$(date -Is)] running dynamic contact-budget smoke"
  python -u scripts/warp_ppo.py \
    --suite libero_spatial --task_id 0 --num_worlds 1024 --rollout_len 32 \
    --max_episode_steps 220 --iters 10 --control_freq 20 --device cuda \
    --simplify --position_control --reach 1.0 \
    --position_delta_scale "$POSITION_DELTA_SCALE" --init_logstd "$INIT_LOGSTD" \
    --con "$CON" --jac "$JAC" --save "$BUDGET_DIR" --save_every 5 >"$BUDGET_LOG" 2>&1 || {
      echo "[$(date -Is)] contact-budget smoke failed; see $BUDGET_LOG"
      exit 1
    }

  if grep -Eq '^(ncon|nefc) overflow' "$BUDGET_LOG"; then
    echo "[$(date -Is)] contact-budget overflow detected; refusing formal run"
    exit 1
  fi

  BUDGET_DIR="$BUDGET_DIR" python - <<'PY' || {
import json
import math
import os
from pathlib import Path

p = Path(os.environ['BUDGET_DIR']) / 'metrics.jsonl'
rows = [json.loads(line) for line in p.read_text().splitlines()]
assert [row['iter'] for row in rows] == list(range(10)), rows
for row in rows:
    for key in ('return', 'success', 'policy_loss', 'value_loss', 'steps_per_second'):
        assert math.isfinite(row[key]), (key, row)
print('contact-budget smoke metrics verified')
PY
  echo "[$(date -Is)] contact-budget metrics validation failed"
  exit 1
  }
fi

echo "[$(date -Is)] starting formal Warp PPO run"
resume_args=()
if [[ -n "$RESUME" ]]; then
  resume_args=(--resume "$RESUME")
  echo "[$(date -Is)] resuming from $RESUME"
fi
python -u scripts/warp_ppo.py \
  --suite libero_spatial --task_id 0 --num_worlds 1024 --rollout_len 32 \
  --max_episode_steps 220 --iters 1000 --control_freq 20 --device cuda \
  --simplify --position_control --reach 1.0 \
  --position_delta_scale "$POSITION_DELTA_SCALE" --init_logstd "$INIT_LOGSTD" \
  --con "$CON" --jac "$JAC" --save "$RUN_DIR" --save_every 25 \
  "${resume_args[@]}" >>"$TRAIN_LOG" 2>&1 &
train_pid=$!
while kill -0 "$train_pid" 2>/dev/null; do
  if grep -Eq '^(ncon|nefc) overflow' "$TRAIN_LOG"; then
    echo "[$(date -Is)] overflow detected in formal run; terminating PID $train_pid"
    kill -TERM "$train_pid"
    wait "$train_pid" || true
    exit 2
  fi
  sleep 5
done
wait "$train_pid"
status=$?
echo "[$(date -Is)] formal Warp PPO exited with status $status"
exit "$status"
