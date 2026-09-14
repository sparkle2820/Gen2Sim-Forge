#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
mkdir -p /root/w3_baseline
cd /root/ConvexWarp-MJ
python pipeline/experiments/eval_warp_warp_cpu.py \
  --policy openvla_oft \
  --checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --suites libero_10 --task-ids 1 --episodes 5 --steps 528 \
  --output /root/w3_baseline/native_t1.json 2>&1 | tail -40
