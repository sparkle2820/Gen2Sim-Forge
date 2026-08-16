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
cd /root/rlinf_run
{ echo "### budget max_steps=$BUDGET  start=$(date -Is)"; } > "$LOG"
set +e
nice -n 10 /root/miniconda3/envs/rlinf-train/bin/python train_turbovla.py >> "$LOG" 2>&1
rc=$?
set -e
STEPS=$(grep -c "num_trajectories" "$LOG" || true)
grep -q "sitecustomize.*注册失败" "$LOG" && { echo "REGISTRATION FAILED"; exit 5; }
grep -qE "OffScreenRenderEnv|SubprocVectorEnv" "$LOG" && { echo "FELL BACK TO CPU LIBERO"; exit 6; }
grep -q "mujoco_warp" "$LOG" || { echo "MJWarp never loaded"; exit 7; }
# 显式裁决：跑满预算 vs 中途停止。两者 rc 都可能是 0。
if [ "$STEPS" -ge "$BUDGET" ]; then
  VERDICT="COMPLETED"
else
  VERDICT="STOPPED_EARLY"
fi
printf '%s steps=%s/%s rc=%s end=%s\n' "$VERDICT" "$STEPS" "$BUDGET" "$rc" "$(date -Is)" | tee -a "$LOG" > "$DONE"
echo "rc=$rc  $VERDICT  steps=$STEPS/$BUDGET  log=$LOG"
[ "$VERDICT" = "COMPLETED" ] || exit 8
