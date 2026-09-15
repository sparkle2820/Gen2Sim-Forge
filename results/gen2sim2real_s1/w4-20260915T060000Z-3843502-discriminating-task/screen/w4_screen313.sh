#!/bin/bash
# $1 = gpu, $2 = tag, rest = task:cap specs
GPU=$1; TAG=$2; shift 2
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$GPU
export WARP_CACHE_PATH=/root/.cache/warp_screen_$TAG
mkdir -p /root/w4_screen
cd /root/ConvexWarp-MJ
for SPEC in "$@"; do
  T=${SPEC%%:*}; CAP=${SPEC##*:}
  echo "=== task $T cap $CAP $(date -Is) ==="
  timeout 5400 python pipeline/experiments/eval_warp_warp_cpu.py \
    --policy openvla_oft \
    --checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
    --suites libero_10 --task-ids $T --episodes 10 --steps $CAP \
    --output /root/w4_screen/t$T.json 2>&1 | grep -vE "Module |took .* ms|^Warp |^   |^Kernel cache" | tail -5
done
echo "DONE_$TAG $(date -Is)"
touch /root/w4_screen/done_$TAG
