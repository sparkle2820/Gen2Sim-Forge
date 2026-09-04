#!/usr/bin/env bash
# Replay official demonstrations through one global MJWarp solver policy.
set -euo pipefail

SOLVER=${1:?usage: run_solver_fidelity.sh SOLVER [SUITE] [DEMOS] [WORLDS]}
SUITE=${2:-libero_10}
DEMOS=${3:-0,1,2,3,4}
WORLDS=${4:-4}
case "$SOLVER" in
  benchmark|cg|newton) ;;
  *) echo "SOLVER must be benchmark, cg, or newton" >&2; exit 2 ;;
esac

PY=/root/miniconda3/envs/rlinf-train/bin/python
PIPELINE_ROOT=${PIPELINE_ROOT:-/root/pipeline}
SCRIPT=$PIPELINE_ROOT/env/test_warp_torque_osc_libero.py
export LIBERO_ROOT=${LIBERO_ROOT:-/root/openvla-oft/LIBERO}
export PYTHONPATH=$PIPELINE_ROOT/env:$PIPELINE_ROOT/eval:${LIBERO_ROOT:-/root/openvla-oft/LIBERO}${PYTHONPATH:+:$PYTHONPATH}
export MUJOCO_GL=${MUJOCO_GL:-osmesa}

TASK_COUNT_OUTPUT=$(
  "$PY" - "$SUITE" <<'PY'
import sys
from libero.libero import benchmark

suite = sys.argv[1]
benchmarks = benchmark.get_benchmark_dict()
if suite not in benchmarks:
    raise SystemExit(f"unknown LIBERO suite: {suite}")
print(f"TASK_COUNT={benchmarks[suite]().n_tasks}")
PY
)
TASK_COUNT=$(printf '%s\n' "$TASK_COUNT_OUTPUT" | sed -n 's/^TASK_COUNT=//p' | tail -1)
if [[ ! "$TASK_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "failed to obtain a positive TASK_COUNT; raw output follows:" >&2
  printf '%s\n' "$TASK_COUNT_OUTPUT" >&2
  exit 2
fi

echo "### FIDELITY_START solver=$SOLVER suite=$SUITE tasks=$TASK_COUNT demos=$DEMOS worlds=$WORLDS time=$(date -Is)"
for ((task_id = 0; task_id < TASK_COUNT; task_id++)); do
  echo "### TASK_START task=$task_id solver=$SOLVER time=$(date -Is)"
  "$PY" "$SCRIPT" \
    --suite "$SUITE" \
    --task_id "$task_id" \
    --demo_ids "$DEMOS" \
    --worlds "$WORLDS" \
    --device cuda \
    --mjwarp_compatibility zero_box_mesh_margins \
    --physics_solver "$SOLVER" \
    --skip_reward
  echo "### TASK_DONE task=$task_id solver=$SOLVER time=$(date -Is)"
done
echo "### FIDELITY_DONE solver=$SOLVER suite=$SUITE time=$(date -Is)"
