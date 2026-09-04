#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
RUN_ROOT=${RUN_ROOT:-"$ROOT/runs_warp_ppo"}
RUN_TAG=${RUN_TAG:-"spatial_t0_staged"}
RUN_DIR="$RUN_ROOT/$RUN_TAG"
WATCH_LOG="$RUN_ROOT/$RUN_TAG.watch.log"
TRAIN_LOG="$RUN_ROOT/$RUN_TAG.log"
SMOKE_DIR="$RUN_ROOT/${RUN_TAG}_smoke"
SMOKE_LOG="$RUN_ROOT/$RUN_TAG.smoke.log"
BUDGET_DIR="$RUN_ROOT/${RUN_TAG}_budget_smoke"
BUDGET_LOG="$RUN_ROOT/$RUN_TAG.budget_smoke.log"
BENCH_LOG="$RUN_ROOT/$RUN_TAG.bench.log"

SUITE=${SUITE:-libero_spatial}
TASK_ID=${TASK_ID:-0}
WORLDS=${WORLDS:-512}
ROLLOUT_LEN=${ROLLOUT_LEN:-32}
MAX_EPISODE_STEPS=${MAX_EPISODE_STEPS:-220}
ITERS=${ITERS:-1000}
CONTROL_FREQ=${CONTROL_FREQ:-20}
CON=${CON:-1024}
JAC=${JAC:-1600}
KP=${KP:-100}
KV=${KV:-20}
POSITION_DELTA_SCALE=${POSITION_DELTA_SCALE:-0.01}
INIT_LOGSTD=${INIT_LOGSTD:--2.5}
REACH_WEIGHT=${REACH_WEIGHT:-1.0}
SUCCESS_BONUS=${SUCCESS_BONUS:-1.0}
GPU=${GPU:-}
RESUME=${RESUME:-}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
RUN_DEMO_SMOKE=${RUN_DEMO_SMOKE:-0}

mkdir -p "$RUN_ROOT"
exec >>"$WATCH_LOG" 2>&1
cd "$ROOT"

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
export MUJOCO_GL=${MUJOCO_GL:-osmesa}

echo "[$(date -Is)] runner started: suite=$SUITE task=$TASK_ID worlds=$WORLDS gpu=${GPU:-current}"
"$PYTHON" - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    raw = version("mujoco-warp")
except PackageNotFoundError as exc:
    raise SystemExit("mujoco-warp is not installed; run: pip install 'mujoco-warp>=3.10.0.2,<4'") from exc
parts = tuple(int(part) for part in raw.split(".") if part.isdigit())
if parts < (3, 10, 0, 2):
    raise SystemExit(f"mujoco-warp {raw} is too old; require >=3.10.0.2")
print(f"mujoco-warp={raw}")
PY

common_args=(
  --suite "$SUITE" --task_id "$TASK_ID"
  --control_freq "$CONTROL_FREQ" --device cuda
  --position_control --kp "$KP" --kv "$KV"
  --position_delta_scale "$POSITION_DELTA_SCALE" --init_logstd "$INIT_LOGSTD"
  --reward_mode staged --reach "$REACH_WEIGHT" --success_bonus "$SUCCESS_BONUS"
  --con "$CON" --jac "$JAC" --fail_on_unstable
)

validate_metrics() {
  local path=$1 expected=$2
  METRICS_PATH="$path" EXPECTED_ROWS="$expected" "$PYTHON" - <<'PY'
import json
import math
import os
from pathlib import Path

rows = [json.loads(line) for line in Path(os.environ["METRICS_PATH"]).read_text().splitlines()]
expected = int(os.environ["EXPECTED_ROWS"])
assert [row["iter"] for row in rows] == list(range(expected)), rows
for row in rows:
    assert row["unstable_worlds"] == 0, row
    assert row["nonfinite_reward_worlds"] == 0, row
    for key in (
        "return", "policy_loss", "value_loss", "steps_per_second",
        "reward_potential_delta", "reward_grasped", "reward_lifted", "reward_transported",
    ):
        assert math.isfinite(row[key]), (key, row)
print(f"validated {expected} metric rows")
PY
}

if [[ "$SKIP_PREFLIGHT" != 1 ]]; then
  if [[ "$RUN_DEMO_SMOKE" == 1 ]]; then
    echo "[$(date -Is)] staged reward demonstration smoke"
    "$PYTHON" -u scripts/test_warp_staged_reward.py \
      --suite "$SUITE" --task_id "$TASK_ID" >"$RUN_ROOT/$RUN_TAG.reward_smoke.log" 2>&1
  fi

  echo "[$(date -Is)] controlled CPU-vs-MJWarp fidelity gate"
  "$PYTHON" -u scripts/warp_vec_bench.py \
    --suite "$SUITE" --task_id "$TASK_ID" --worlds 1 --steps 20 \
    --position_control --kp "$KP" --kv "$KV" --verify_cpu --verify_controlled \
    --con "$CON" --jac "$JAC" >"$BENCH_LOG" 2>&1

  rm -rf "$SMOKE_DIR"
  echo "[$(date -Is)] 64-world PPO API smoke"
  "$PYTHON" -u scripts/warp_ppo.py \
    "${common_args[@]}" --num_worlds 64 --rollout_len 8 \
    --max_episode_steps 12 --iters 2 --epochs 1 --minibatches 1 \
    --save "$SMOKE_DIR" --save_every 1 >"$SMOKE_LOG" 2>&1
  validate_metrics "$SMOKE_DIR/metrics.jsonl" 2

  rm -rf "$BUDGET_DIR"
  echo "[$(date -Is)] full-world original-collision budget smoke"
  "$PYTHON" -u scripts/warp_ppo.py \
    "${common_args[@]}" --num_worlds "$WORLDS" --rollout_len "$ROLLOUT_LEN" \
    --max_episode_steps "$MAX_EPISODE_STEPS" --iters 10 --epochs 2 --minibatches 4 \
    --save "$BUDGET_DIR" --save_every 5 >"$BUDGET_LOG" 2>&1
  if grep -Eq '^(ncon|nefc) overflow' "$BUDGET_LOG"; then
    echo "[$(date -Is)] contact budget overflow; refusing formal run"
    exit 2
  fi
  validate_metrics "$BUDGET_DIR/metrics.jsonl" 10
fi

resume_args=()
if [[ -n "$RESUME" ]]; then
  resume_args=(--resume "$RESUME")
fi

echo "[$(date -Is)] starting formal MJWarp PPO run"
"$PYTHON" -u scripts/warp_ppo.py \
  "${common_args[@]}" --num_worlds "$WORLDS" --rollout_len "$ROLLOUT_LEN" \
  --max_episode_steps "$MAX_EPISODE_STEPS" --iters "$ITERS" \
  --save "$RUN_DIR" --save_every 25 "${resume_args[@]}" >>"$TRAIN_LOG" 2>&1 &
train_pid=$!
trap 'kill -TERM "$train_pid" 2>/dev/null || true' EXIT INT TERM
while kill -0 "$train_pid" 2>/dev/null; do
  if grep -Eq '^(ncon|nefc) overflow' "$TRAIN_LOG"; then
    echo "[$(date -Is)] overflow detected; terminating PID $train_pid"
    kill -TERM "$train_pid" 2>/dev/null || true
    wait "$train_pid" || true
    exit 2
  fi
  sleep 5
done
set +e
wait "$train_pid"
status=$?
set -e
trap - EXIT INT TERM
echo "[$(date -Is)] formal run exited with status $status"
exit "$status"
