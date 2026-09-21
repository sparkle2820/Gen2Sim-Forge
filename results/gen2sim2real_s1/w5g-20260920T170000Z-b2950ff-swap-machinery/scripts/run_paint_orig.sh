#!/bin/bash
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate hy3d
export CUDA_VISIBLE_DEVICES=0
LOG=/root/c8_paint_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
python -u /root/paint_original_geometry.py > "$LOG" 2>&1
echo "退出码 $?"
grep -E "^\[|权重加载|成功|待上色" "$LOG" | tail -24
