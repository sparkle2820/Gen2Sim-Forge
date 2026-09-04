#!/usr/bin/env bash
# One LIBERO suite, 10 tasks x 20 episodes = 200 episodes, frozen and deterministic.
#
# Four invocations produce the 800-episode four-suite table.  It is split by
# suite because 40 task models do not fit on one 24 GiB rank: construction costs
# only 1.53 GiB, but the first reset() builds one MJWarp render context per
# distinct model at ~0.87 GiB, and 40 of them OOM inside create_render_context
# (measured 2026-08-25: 8 tasks 7.18 GiB, 20 tasks 17.26 GiB, 40 tasks OOM).
# Ten tasks per rank is the footprint the libero_10 evaluation has already
# completed twice.
#
# Usage: run_suite_eval.sh <suite> <tag> [base|residual]
set -uo pipefail

SUITE="${1:?usage: run_suite_eval.sh <suite> <tag> [base|residual]}"
TAG="${2:?missing run tag, e.g. r1}"
ARM="${3:-base}"

case "$SUITE" in
  libero_spatial|libero_object|libero_goal|libero_10) ;;
  *) echo "unknown suite: $SUITE" >&2; exit 2 ;;
esac
case "$ARM" in base|residual) ;; *) echo "unknown arm: $ARM" >&2; exit 2 ;; esac
# 求解器是一条真实的物理臂，必须进文件名，否则诊断负对照会覆盖生产结果。
# 生产默认回到 LIBERO 的 NEWTON；CG 仅在显式请求时保留作历史/负对照。
SOLVER="${RLINF_EVAL_SOLVER:-newton}"
case "$SOLVER" in cg|newton) ;; *) echo "unknown solver: $SOLVER" >&2; exit 2 ;; esac
export RLINF_EVAL_SOLVER="$SOLVER"

export RLINF_RUN_DIR=/root/rlinf_run
export EMBODIED_PATH=/root/vendor/RLinf/examples/embodiment
export PYTHONPATH=/root/rlinf_run:/root/openvla-oft/scripts:/root/TurboVLA:/root/openvla-oft/LIBERO:/root/vendor/RLinf
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
# Every verified benign fix that is not already unconditional lives here.
# The clamp order is the one that still needs an explicit switch; the nullspace
# reference, settle isolation, persistent-state clearing on full reset and the
# non-finite guard are all on by default in the production sources.
export MJWARP_GL_CLAMP_ORDER=${MJWARP_GL_CLAMP_ORDER:-1}
export RLINF_REGISTER_TURBOVLA=1
export RLINF_GLOBAL_TRAINING=1
export RLINF_CONFIG_NAME=turbovla_ppo_global

IFS=',' read -r -a _devices <<< "$CUDA_VISIBLE_DEVICES"
WORLD_SIZE=${#_devices[@]}
[ "$WORLD_SIZE" -gt 0 ] || { echo "CUDA_VISIBLE_DEVICES names no devices" >&2; exit 2; }

PY=/root/miniconda3/envs/rlinf-train/bin/python
RUNTIME=/root/rlinf_run
SCRIPTS=/root/openvla-oft/scripts
STEM="suite_eval_${SUITE}_${ARM}_${SOLVER}_${TAG}"
LOG="$RUNTIME/$STEM.log"
DONE="$RUNTIME/$STEM.DONE"
SPEC="$RUNTIME/config/suite_eval_${SUITE}_${SOLVER}.json"
PLAN="$RUNTIME/$STEM.plan.json"
GENERATED_ENV="$RUNTIME/config/env/libero_global_generated.yaml"

export RLINF_EVAL_SUITE="$SUITE"
export RLINF_EVAL_ARM="$ARM"
export RLINF_EVAL_PLAN="$PLAN"
export RLINF_EVAL_DO_SAMPLE=0
export RLINF_EVAL_OUTPUT="$RUNTIME/$STEM.json"

rm -f "$RLINF_EVAL_OUTPUT" "$DONE"

"$PY" - "$SUITE" "$WORLD_SIZE" "$SPEC" "$SOLVER" <<'PY' || exit 2
import json, sys
sys.path.insert(0, "/root/rlinf_run")
from rlinf_suite_frozen_eval import suite_spec
suite, world_size, out, solver = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
with open(out, "w") as fh:
    json.dump(suite_spec(suite, world_size=world_size, physics_solver=solver), fh, indent=2)
    fh.write("\n")
PY

"$PY" "$RUNTIME/compile_global_run.py" \
  --spec "$SPEC" --plan-output "$PLAN" --env-output "$GENERATED_ENV" \
  --world-size "$WORLD_SIZE" || exit 2

{
  echo "### SUITE EVAL suite=$SUITE arm=$ARM tag=$TAG start=$(date -Is)"
  echo "### CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world_size=$WORLD_SIZE"
  echo "### MJWARP_GL_CLAMP_ORDER=$MJWARP_GL_CLAMP_ORDER do_sample=$RLINF_EVAL_DO_SAMPLE solver=$SOLVER"
  echo "### spec sha256=$(sha256sum "$SPEC" | cut -d' ' -f1)"
  "$PY" - "$PLAN" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print("### registry_sha256=" + p["registry_sha256"])
print("### plan_sha256=" + p["plan_sha256"])
print("### canonical_tasks=" + ",".join(x["canonical_id"] for x in p["tasks"]))
PY
  echo "### code sha256:"
  for f in mjwarp_libero_env.py rlinf_turbovla_policy.py turbovla_residual_actor.py \
           warp_vec_env.py warp_torque_osc.py warp_flow_observation.py \
           rlinf_libero_adapter.py rlinf_global_training.py \
           mjwarp_newton_pivot_floor.py; do
    echo "###   $(sha256sum "$SCRIPTS/$f" | cut -c1-16) $f"
  done
  for f in rlinf_suite_frozen_eval.py compile_global_run.py run_suite_eval.sh \
           config/turbovla_ppo_global.yaml config/model/turbovla_residual_global.yaml \
           config/env/libero_global_generated.yaml; do
    echo "###   $(sha256sum "$RUNTIME/$f" | cut -c1-16) $f"
  done
} > "$LOG"

cd "$RUNTIME" || exit 2
nice -n 10 "$PY" "$RUNTIME/rlinf_suite_frozen_eval.py" >> "$LOG" 2>&1
rc=$?

# A crashed run is not a zero-success run.  Record which one this was.
# A smoke run legitimately produces no result JSON; calling that FAILED would
# leave a .DONE that reads like a real failure.
if [ "$rc" -ne 0 ]; then
  STATUS=FAILED
elif [ "${RLINF_EVAL_SMOKE_ONLY:-0}" = "1" ]; then
  STATUS=SMOKE_PASS
elif [ -s "$RLINF_EVAL_OUTPUT" ]; then
  STATUS=COMPLETED
else
  STATUS=FAILED_NO_OUTPUT
fi
printf '%s rc=%s suite=%s arm=%s tag=%s end=%s output=%s\n' \
  "$STATUS" "$rc" "$SUITE" "$ARM" "$TAG" "$(date -Is)" "$RLINF_EVAL_OUTPUT" \
  | tee -a "$LOG" > "$DONE"
echo "$STATUS rc=$rc log=$LOG"
exit "$rc"
