#!/bin/bash
# M1.2 第二片：四件。切片推进而非通宵长跑——每片约 17 分钟，
# 与本场一直在跑的评测同一量级，不需要占卡一夜。
# 已完成：tomato_sauce(M0)、milk、plate。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate hy3d
export CUDA_VISIBLE_DEVICES=0
LOG=/root/m1_slice5_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
for name in red_coffee_mug white_yellow_mug wine_bottle tomato_sauce; do
  IMG=/root/gen_inputs_v3/$name/${name}_az035.png
  OUT=/root/m1_slice/$name
  [ -f "$IMG" ] || { echo "  缺输入图 $IMG"; continue; }
  mkdir -p "$OUT"
  t0=$(date +%s)
  python -u /root/hy3d_gen.py --image "$IMG" --out "$OUT" --name "$name" >> "$LOG" 2>&1
  rc=$?; t1=$(date +%s)
  echo "$name  退出码 $rc  耗时 $((t1-t0)) s  产物 $(ls "$OUT"/*.glb 2>/dev/null | wc -l) 个"
done
echo "=== 拓扑汇总"
grep -E "^seed" "$LOG" | tail -12
