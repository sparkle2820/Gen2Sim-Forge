#!/usr/bin/env bash
# Compile and run the registry-wide RLinf lane. No task IDs belong in this file.
set -euo pipefail

LOG="${1:-/root/rlinf_run/global_$(date +%Y%m%d_%H%M%S).log}"
DONE="${LOG%.log}.DONE"
PLAN="${LOG%.log}.plan.json"
rm -f "$DONE"

export RLINF_RUN_DIR=/root/rlinf_run
export EMBODIED_PATH=/root/vendor/RLinf/examples/embodiment
export PYTHONPATH=/root/rlinf_run:/root/openvla-oft/scripts:/root/TurboVLA:/root/openvla-oft/LIBERO:/root/vendor/RLinf
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=${MUJOCO_GL:-osmesa}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export MJWARP_GL_CLAMP_ORDER=${MJWARP_GL_CLAMP_ORDER:-1}
export RLINF_REGISTER_TURBOVLA=1
export RLINF_GLOBAL_TRAINING=1
export RLINF_CONFIG_NAME=turbovla_ppo_global

IFS=',' read -r -a _global_devices <<< "$CUDA_VISIBLE_DEVICES"
WORLD_SIZE=${#_global_devices[@]}
if [ "$WORLD_SIZE" -le 0 ]; then
  echo "CUDA_VISIBLE_DEVICES names no devices" >&2
  exit 2
fi

SCRIPTS=/root/openvla-oft/scripts
RUNTIME=/root/rlinf_run
PY=/root/miniconda3/envs/rlinf-train/bin/python
SPEC="${RLINF_GLOBAL_SPEC:-$RUNTIME/config/global_training.json}"
if [ ! -f "$SPEC" ]; then
  echo "global training spec does not exist: $SPEC" >&2
  exit 2
fi
GENERATED_ENV="$RUNTIME/config/env/libero_global_generated.yaml"

"$PY" "$RUNTIME/compile_global_run.py" \
  --spec "$SPEC" --plan-output "$PLAN" --env-output "$GENERATED_ENV" \
  --world-size "$WORLD_SIZE"

INSTALLER="$RUNTIME/install_global_training_contracts.py"
MANAGER=/root/vendor/RLinf/rlinf/hybrid_engines/fsdp/fsdp_model_manager.py
ENV_WORKER=/root/vendor/RLinf/rlinf/workers/env/env_worker.py
ACTOR_WORKER=/root/vendor/RLinf/rlinf/workers/actor/fsdp_actor_worker.py
ASYNC_WORKER=/root/vendor/RLinf/rlinf/workers/actor/async_ppo_fsdp_worker.py
EMBODIED_TYPES=/root/vendor/RLinf/rlinf/data/schema/embodied_types.py
"$PY" "$INSTALLER" optimizer "$MANAGER"
"$PY" "$INSTALLER" observation-metadata "$EMBODIED_TYPES"
"$PY" "$INSTALLER" task-slots "$ENV_WORKER" EnvWorker compute_advantages_and_returns rollout_batch
"$PY" "$INSTALLER" task-slots "$ACTOR_WORKER" EmbodiedFSDPActor compute_advantages_and_returns self.rollout_batch
"$PY" "$INSTALLER" task-slots "$ASYNC_WORKER" AsyncPPOEmbodiedFSDPActor compute_advantages_and_returns self.rollout_batch
"$PY" "$RUNTIME/install_embodied_metric_validity_fix.py" "$ACTOR_WORKER"

BUDGET=$(grep -oP '^\s*max_steps:\s*\K\d+' "$RUNTIME/config/turbovla_ppo_global.yaml" | head -1)
for override in "${@:2}"; do
  case "$override" in
    runner.max_steps=*|+runner.max_steps=*|++runner.max_steps=*)
      BUDGET=${override#*=}
      [[ "$BUDGET" =~ ^[1-9][0-9]*$ ]] || exit 2
      ;;
  esac
done

{
  echo "### GLOBAL registry-wide run start=$(date -Is) budget=$BUDGET"
  echo "### CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES world_size=$WORLD_SIZE"
  echo "### MJWARP_GL_CLAMP_ORDER=$MJWARP_GL_CLAMP_ORDER"
  echo "### spec=$SPEC sha256=$(sha256sum "$SPEC" | cut -d' ' -f1)"
  "$PY" - "$PLAN" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print("### registry_sha256=" + p["registry_sha256"])
print("### plan_sha256=" + p["plan_sha256"])
print("### canonical_tasks=" + ",".join(x["canonical_id"] for x in p["tasks"]))
PY
  echo "### code sha256:"
  for file in rlinf_global_training.py rlinf_libero_adapter.py predicate_progress.py \
      osc_mass_solve.py mjwarp_libero_env.py rlinf_turbovla_policy.py \
      turbovla_residual_actor.py warp_torque_osc.py warp_vec_env.py; do
    echo "###   $(sha256sum "$SCRIPTS/$file" | cut -c1-16) $file"
  done
  for file in rlinf_global_runtime.py global_run_verdict.py \
      install_global_training_contracts.py run_global.sh \
      config/turbovla_ppo_global.yaml config/global_training.json \
      config/env/libero_global_generated.yaml \
      config/model/turbovla_residual_global.yaml; do
    echo "###   $(sha256sum "$RUNTIME/$file" | cut -c1-16) $file"
  done
} > "$LOG"

set +e
cd "$RUNTIME"
nice -n 10 "$PY" train_turbovla.py "${@:2}" >> "$LOG" 2>&1
rc=$?
set -e
STEPS=$(grep -c "num_trajectories" "$LOG" || true)
# `sitecustomize.py` deliberately announces the installed global GAE hook on
# interpreter startup.  That line is useful in the training log, but command
# substitution captures stdout and previously turned VERDICT into a two-line
# string.  The classifier's contract is that its final line is the verdict;
# keep startup diagnostics out of the machine-readable sentinel.
VERDICT=$(env RLINF_GLOBAL_TRAINING=0 RLINF_REGISTER_TURBOVLA=0 \
  "$PY" "$RUNTIME/global_run_verdict.py" "$LOG" \
  --rc "$rc" --steps "$STEPS" --budget "$BUDGET")

printf '%s steps=%s/%s rc=%s end=%s plan=%s\n' \
  "$VERDICT" "$STEPS" "$BUDGET" "$rc" "$(date -Is)" "$PLAN" | tee -a "$LOG" > "$DONE"
echo "rc=$rc verdict=$VERDICT steps=$STEPS/$BUDGET log=$LOG plan=$PLAN"
[ "$VERDICT" = COMPLETED ]
