#!/bin/bash
# D3r 构建：与 run_d3a_build.sh 同序，只把第 1 步换成 build_d3r.py，并加第 5 步摆放核验。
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
echo "moka_pot_handle.xml 被引用处（空 = 无场景使用）:"
grep -rln "moka_pot_handle" /root/openvla-oft/LIBERO/libero --include=*.py --include=*.bddl 2>/dev/null | head
echo "=== 1/5 换几何+贴图（6 件，新摆放）==="
python -u build_d3r.py || { echo "中止：build_d3r 失败"; exit 1; }
echo "=== 2/5 碰撞体（同 6 件，standard 档，单线程）==="
python -u build_d2a.py
echo "=== 3/5 质量钉回 ==="
python -u preserve_mass.py 2>&1 | tail -6
echo "=== 4/5 加载自检 ==="
python -u mj_load_check.py 2>&1 | tail -4
echo "=== 5/5 摆放核验（只读）==="
OMP_NUM_THREADS=4 python -u pose_verify_d3r.py
echo "=== D3r 构建完成 ==="
