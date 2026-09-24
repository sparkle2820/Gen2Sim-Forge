#!/bin/bash
# D3h 构建：与 run_d3r_build.sh 逐步相同，只把两只杯子的生成源换成 az125 输入图的产物（§55）。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export OMP_NUM_THREADS=1
cd /root
echo "=== 确认已还原、无评测在跑 ==="
python count_prims.py 2>&1 | grep -E "资产状态"
python count_prims.py 2>&1 | grep -q "18/18 件与备份一致" || { echo "未还原，中止"; exit 1; }
pgrep -f "[r]un_libero_eval" >/dev/null && { echo "有评测在跑，中止"; exit 1; }
echo "=== 1/5 换几何+贴图（6 件，新摆放；两只杯子用 az125 产物）==="
python -u build_d3r.py --tag d3h --src-dir red_coffee_mug=/root/m1_az125_painted \
    --src-dir white_yellow_mug=/root/m1_az125_painted || { echo "中止：build 失败"; exit 1; }
echo "=== 2/5 碰撞体（同 6 件，standard 档，单线程）==="
python -u build_d2a.py
echo "=== 3/5 质量钉回 ==="
python -u preserve_mass.py 2>&1 | tail -6
echo "=== 4/5 加载自检 ==="
python -u mj_load_check.py 2>&1 | tail -4
echo "=== 5/5 摆放核验（只读）==="
OMP_NUM_THREADS=4 python -u pose_verify_d3r.py D3h
echo "=== D3h 构建完成 ==="
