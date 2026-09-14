#!/bin/bash
# $1 mode (explicit|config)  $2 tag  $3 gpu  $4 episodes
MODE=${1:-explicit}; TAG=${2:-$MODE}; GPU=${3:-0}; EPS=${4:-5}
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p /root/w3_reset
python /root/w3_probe_reset.py --mode $MODE --episodes $EPS \
  --suite libero_10 --task-id 1 --steps 288 --resolution 256 \
  --output /root/w3_reset/$TAG.json 2>&1 \
  | grep -v 'Module \|took .* ms\|^Warp \|^   \|^Kernel cache' | tail -30
