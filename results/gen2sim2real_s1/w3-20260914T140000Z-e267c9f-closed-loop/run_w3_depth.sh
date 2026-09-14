#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft
export MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=1
python /root/w3_probe_depth.py 2>&1 | grep -v 'Module \|took .* ms\|Warning'
