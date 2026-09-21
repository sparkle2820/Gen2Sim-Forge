#!/bin/bash
# M1.2 切片：两件物体的形状生成，验证批量入口在 tomato_sauce 之外也成立。
# 不是全量 216 件的长跑——那需要占卡一夜，得先拿到授权。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate hy3d
export CUDA_VISIBLE_DEVICES=0      # 评测用 GPU1，生成走 GPU0，互不干扰
LOG=/root/m1_slice_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
for name in milk plate; do
  IMG=/root/gen_inputs_v3/$name/${name}_az035.png
  OUT=/root/m1_slice/$name
  if [ ! -f "$IMG" ]; then echo "  缺输入图 $IMG"; continue; fi
  mkdir -p "$OUT"
  echo "=== $name" | tee -a "$LOG"
  t0=$(date +%s)
  python -u /root/hy3d_gen.py --image "$IMG" --out "$OUT" --name "$name" \
    >> "$LOG" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "  退出码 $rc  耗时 $((t1-t0)) s" | tee -a "$LOG"
  ls -la "$OUT" 2>/dev/null | grep -E "\.glb|\.obj" | head -5
done
echo "=== 汇总"
grep -E "seed|elapsed|volume|Traceback|Error" "$LOG" | tail -12
