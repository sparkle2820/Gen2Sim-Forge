#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=1
mkdir -p /root/w3_probe
python /root/w3_probe_scene.py 2>&1 | grep -v 'Warning\|warning' | tail -60
