#!/bin/bash
# D3t 构建：与 D3h 同源同代码，唯一差别是贴图写法修好（uv_fix，§58），§59。
# 贴图用修后写法（uv_fix，§58），加载自检输出不截尾（旧版 tail -4 让守卫只看到 3 行）。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1
cd /root
python count_prims.py 2>&1 | grep -q "18/18 件与备份一致" || { echo "未还原，中止"; exit 1; }
pgrep -f "[r]un_libero_eval.py --pretrained_checkpoint /root/turbovla" >/dev/null && { echo "本线有评测在跑，中止"; exit 1; }
echo "=== 1/6 换几何+贴图（6 件，Hunyuan3D（与 D3h 同源），新摆放，修后贴图）==="

python -u build_d3r.py --tag d3t --generator hunyuan3d-2.1 --src-dir red_coffee_mug=/root/m1_az125_painted --src-dir white_yellow_mug=/root/m1_az125_painted || { echo "中止：build 失败"; exit 1; }
echo "=== 2/6 碰撞体（同 6 件，standard 档，单线程）==="
python -u build_d2a.py
echo "=== 3/6 质量钉回 ==="
python -u preserve_mass.py 2>&1 | tail -6
echo "=== 4/6 加载自检 ==="
python -u mj_load_check.py 2>&1 | grep -E "^[[:space:]]+(OK|FAIL)|加载通过"
echo "=== 5/6 摆放核验（只读）==="
OMP_NUM_THREADS=4 python -u pose_verify_d3r.py D3t
echo "=== 6/6 渲染核验（只读）==="
python -u render_swapped.py d3t
echo "=== D3t 构建完成 ==="
