#!/bin/bash
# 高清 rollout：run_libero_eval 的 env_img_res 默认 256，放大必糊。
# 盒子上当前是 C7 的资产，用 512 重跑一遍拿清晰画面（不为取数，只为看得清）。
set -u
pkill -f run_libero_eval 2>/dev/null; sleep 3
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES=1
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES=1
cd /root/openvla-oft
LOG=/root/hires_rollout_$(date +%Y%m%d_%H%M%S).log
python -u experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --task_suite_name libero_10 --num_trials_per_task 1 --env_img_res 512 \
  > "$LOG" 2>&1
echo "退出码 $?"
grep -E "Overall success" -A1 "$LOG" | tail -2
ls -t rollouts/*/ | head -2
