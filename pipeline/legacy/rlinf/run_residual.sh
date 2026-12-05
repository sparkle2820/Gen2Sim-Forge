#!/usr/bin/env bash
# 残差 PPO 基线（路线 §4 第一步）。
#
# ⚠️ 这个脚本存在的一半理由是让「跑完了」和「死了」可区分。
# 上一跑 rc=0 退出、GPU 归零、日志停更 4 小时，而我用 `pgrep -f train_turbovla`
# 查活，匹配到的是**发出该命令的 shell 自己**，于是连报两次「在跑」。
# 真因是配置里 `max_steps: 2` 没改（`max_epochs` 在它之下不起作用），
# 它其实是按吩咐正常跑完的。两种情况长得一模一样，所以现在显式记录。
set -euo pipefail
LOG="${1:-/root/rlinf_run/residual_$(date +%H%M%S).log}"
DONE="${LOG%.log}.DONE"
rm -f "$DONE"
export RLINF_RUN_DIR=/root/rlinf_run
export EMBODIED_PATH=/root/vendor/RLinf/examples/embodiment
export PYTHONPATH=/root/rlinf_run:/root/openvla-oft/scripts:/root/TurboVLA:/root/openvla-oft/LIBERO:/root/vendor/RLinf
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=1
export RLINF_REGISTER_TURBOVLA=1
export RLINF_CONFIG_NAME=turbovla_ppo_libero_residual
CFG=/root/rlinf_run/config/turbovla_ppo_libero_residual.yaml
BUDGET=$(grep -oP '^\s*max_steps:\s*\K\d+' "$CFG" | head -1)
BUDGET_SOURCE=config
# Hydra overrides are part of the run contract too.  Previously a diagnostic
# launched with `++runner.max_steps=1` really stopped after one step, while this
# wrapper still compared it with the YAML's 40-step budget and mislabeled the
# deliberate short run STOPPED_EARLY.  Derive the adjudication budget from the
# exact argv that Hydra sees, refusing malformed values instead of guessing.
for override in "${@:2}"; do
  case "$override" in
    runner.max_steps=*|+runner.max_steps=*|++runner.max_steps=*)
      candidate=${override#*=}
      [[ "$candidate" =~ ^[1-9][0-9]*$ ]] || {
        echo "invalid runner.max_steps override: $override" >&2
        exit 2
      }
      BUDGET=$candidate
      BUDGET_SOURCE=argv
      ;;
  esac
done
cd /root/rlinf_run
# 环境变量不会进 hydra 的 config.yaml 快照。`MJWARP_GL_CLAMP_ORDER` 决定用哪个
# 着色器合成顺序，是会改变观测分布的 arm 变量 —— 不记进日志头的话，「这一跑用的
# 哪个着色器」事后只能靠记得当时怎么启动的。本次调查已经因为「arm 靠记忆而非产物」
# 差点跑废一次 4 小时的实验（漏了 rollout.model.precision）。argv 一并记下，
# 这样 hydra override 也留在产物里。
{ echo "### budget max_steps=$BUDGET source=$BUDGET_SOURCE  start=$(date -Is)"
  echo "### env: MJWARP_GL_CLAMP_ORDER=${MJWARP_GL_CLAMP_ORDER:-0} MUJOCO_GL=${MUJOCO_GL:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
  echo "### argv: ${*:-（无 override）}"
  # 代码级改动（例如零空间参考修复、gl clamp）不会进 hydra 的 config.yaml 快照，
  # 所以 arm 也无法从配置证明。记下关键脚本的 md5，这样「这一跑跑的是哪个版本的
  # 环境/控制器代码」是从产物读出来的，而不是靠记得当时同步过什么。
  echo "### code md5:"
  for f in mjwarp_libero_env.py warp_vec_env.py warp_torque_osc.py \
           turbovla_residual_actor.py rlinf_turbovla_policy.py \
           warp_flow_observation.py mjwarp_gl_clamp.py; do
    if [ -f "/root/openvla-oft/scripts/$f" ]; then
      echo "###   $(md5sum "/root/openvla-oft/scripts/$f" | cut -c1-12)  $f"
    fi
  done; } > "$LOG"
VENDOR_ACTOR=/root/vendor/RLinf/rlinf/workers/actor/fsdp_actor_worker.py
if [ -f "$VENDOR_ACTOR" ]; then
  METRIC_PATCHER=/root/rlinf_run/install_embodied_metric_validity_fix.py
  if [ -f "$METRIC_PATCHER" ]; then
    /root/miniconda3/envs/rlinf-train/bin/python \
      "$METRIC_PATCHER" "$VENDOR_ACTOR" >> "$LOG" 2>&1
  else
    echo "valid-only metric installer missing: $METRIC_PATCHER" >&2
    exit 10
  fi
  echo "###   $(md5sum "$VENDOR_ACTOR" | cut -c1-12)  vendor/fsdp_actor_worker.py" >> "$LOG"
fi
set +e
# $1 is the log path; everything after it is forwarded verbatim to hydra.
# Overrides go through hydra rather than being edited into the shared
# config, so the run's OWN config.yaml snapshot records which arm it was:
# an A/B whose arm is only knowable from how someone remembers launching
# it is not an A/B. "${@:2}" is safe under `set -u` when no extras given.
nice -n 10 /root/miniconda3/envs/rlinf-train/bin/python train_turbovla.py "${@:2}" >> "$LOG" 2>&1
rc=$?
set -e
STEPS=$(grep -c "num_trajectories" "$LOG" || true)
grep -q "sitecustomize.*注册失败" "$LOG" && { echo "REGISTRATION FAILED"; exit 5; }
# The CPU-fallback and MJWarp checks stay as exits -- a scale run that fell back
# should fail loudly here. But they are ALSO the lane distinction, and until now
# that distinction lived only in this exit code: the run's result carried no
# trace of which lane produced it, so once the numbers left this script they
# were indistinguishable. Both lanes emit identical metric keys.
grep -qE "OffScreenRenderEnv|SubprocVectorEnv" "$LOG" && { echo "FELL BACK TO CPU LIBERO"; exit 6; }
grep -q "mujoco_warp" "$LOG" || { echo "MJWarp never loaded"; exit 7; }
# 显式裁决：跑满预算 vs 中途停止。两者 rc 都可能是 0。
if [ "$STEPS" -ge "$BUDGET" ]; then
  VERDICT="COMPLETED"
else
  VERDICT="STOPPED_EARLY"
fi
printf '%s steps=%s/%s rc=%s end=%s\n' "$VERDICT" "$STEPS" "$BUDGET" "$rc" "$(date -Is)" | tee -a "$LOG" > "$DONE"
# Record the lane WITH the result, derived from the log rather than declared:
# a run intended as scale that fell back still completes and still reports clean
# curves, and a declared lane would say `scale` because that is what the
# launcher meant.
RECORD="${LOG%.log}.record.json"
# Hard failure, not a warning. An unrecorded lane means this run's numbers
# cannot later be told apart from the other lane's, and both lanes emit
# identical metric keys. The training itself already completed; a non-zero exit
# here says "this result is not safe to report", which is true.
# Locate the scripts dir: explicit env first, then the places it actually lives.
# The first version demanded EMBODIED_PATH with `${VAR:?}` and neither variable
# is set on the run machine -- so the hard failure would have fired AFTER the
# training finished, which is the worst possible moment to discover a path
# problem. Discovery is not the thing that must fail hard; a MISSING RECORD is.
SCRIPTS=""
for cand in "${EMBODIED_SCRIPTS:-}" "${EMBODIED_PATH:-}/pipeline/scripts" \
            "$HOME/openvla-oft/scripts" "$HOME/embodied-sim-pipeline/pipeline/scripts"; do
  if [ -n "$cand" ] && [ -f "$cand/record_lane.py" ]; then SCRIPTS="$cand"; break; fi
done
if [ -z "$SCRIPTS" ]; then
  echo "LANE RECORD FAILED: record_lane.py not found. Set EMBODIED_SCRIPTS." >&2
  exit 9
fi
python3 "$SCRIPTS/record_lane.py" "$LOG" "$RECORD" "$VERDICT" "$STEPS" "$BUDGET" || {
  echo "refusing to report an unlabelled run"; exit 9; }

echo "rc=$rc  $VERDICT  steps=$STEPS/$BUDGET  log=$LOG"
[ "$VERDICT" = "COMPLETED" ] || exit 8
