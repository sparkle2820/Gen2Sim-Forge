#!/bin/bash
# 512, 1024 and the default 1024_cascade, one process each so the peak is per run.
source /root/miniconda3/etc/profile.d/conda.sh
conda activate trellis2
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
cd /root/TRELLIS2
for pt in 512 1024 1024_cascade; do
  echo "===== $pt ====="
  python /root/w5_trellis_smoke.py --pipeline-type "$pt" --gpu 0 \
      > "/root/w5_smoke_$pt.log" 2>&1
  echo "exit=$?"
  grep -E '^\[|peak_nvidia|peak_torch|weights_mib|total_s|mesh_|texture_format|REFUSED|Error' \
      "/root/w5_smoke_$pt.log" | tail -16
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
done
echo "===== done ====="
