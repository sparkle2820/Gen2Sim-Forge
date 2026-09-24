#!/bin/bash
# 待办 1d：两只杯子改用 az125 输入图重新生成（az035 里杯把被杯身挡住，§52）。
# 只写新目录，不碰 LIBERO 资产，也不覆盖 /root/m1_slice、/root/m1_painted。GPU0；评测在 GPU1。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate hy3d
export CUDA_VISIBLE_DEVICES=0
cd /root
for name in red_coffee_mug white_yellow_mug; do
  t0=$(date +%s)
  python -u /root/hy3d_gen.py --image /root/gen_inputs_v3/$name/${name}_az125.png \
      --out /root/m1_az125_slice/$name --name $name
  echo "$name 形状 退出码 $? 耗时 $(( $(date +%s)-t0 )) s"
done
python -u /root/paint_view.py --objs red_coffee_mug,white_yellow_mug --view 125 \
    --slice /root/m1_az125_slice --out /root/m1_az125_painted
echo "=== 1d 生成完成 ==="
