#!/bin/bash
# 开口容器失败：是模型做不了，还是输入图没让它看见开口？
# 我们的输入是仰角 25 度的斜视图，开口在那个角度很不明显。
# 渲一张仰角 60 度（能明确看见内腔）的输入图重试一个 seed。
# 这个区分决定修复点在渲染还是在生成器。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa
python -u /root/render_inputs_v2.py --objects basket,akita_black_bowl \
  --elevation 60 --azimuths 35 --outdir /root/gen_inputs_top 2>&1 \
  | grep -viE "robosuite|NUMA"
conda deactivate
conda activate hy3d
export CUDA_VISIBLE_DEVICES=0
LOG=/root/topview_retry_$(date +%Y%m%d_%H%M%S).log
for name in basket akita_black_bowl; do
  IMG=/root/gen_inputs_top/$name/${name}_az035.png
  OUT=/root/m1_top/$name
  [ -f "$IMG" ] || { echo "缺 $IMG"; continue; }
  mkdir -p "$OUT"
  t0=$(date +%s)
  python -u /root/hy3d_gen.py --image "$IMG" --out "$OUT" --name "$name" >> "$LOG" 2>&1
  echo "$name 退出码 $? 耗时 $(( $(date +%s)-t0 )) s"
done
echo "=== 拓扑"
grep -E "^seed" "$LOG" | tail -6
