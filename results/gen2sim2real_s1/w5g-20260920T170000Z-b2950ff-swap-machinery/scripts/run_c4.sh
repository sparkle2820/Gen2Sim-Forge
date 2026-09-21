#!/bin/bash
# C4：碰撞体＝standard 全量 + 落定门禁拒收的 4 件分流 thin_wall@0.01。
# 与基线 29/30、C1b 17/30、C2 20/30 同口径：同 ckpt、同 suite、3 局/任务、原始 init_states。
# 这是落定门禁唯一一次在**成功率**上被检验。
set -u
pkill -f run_libero_eval 2>/dev/null; sleep 4
pgrep -f run_libero_eval >/dev/null && { echo "旧进程未退出，中止"; exit 1; }
grep "^init_states:" /root/.libero/config.yaml
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=/root/m2_c4_$STAMP.log
echo "log: $LOG"
cat > /root/m2_c4_inner.sh <<'INNER'
set -u
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES=1
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES=1
cd /root/openvla-oft || exit 1
python -u experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --task_suite_name libero_10 \
  --num_trials_per_task 3
INNER
setsid bash /root/m2_c4_inner.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG" > /root/m2_latest_log
sleep 70
ps -eo pid,args | grep -F run_libero_eval | grep -v grep | head -1 || echo "（进程未起）"
tail -3 "$LOG" | grep -viE "^\s*$"
