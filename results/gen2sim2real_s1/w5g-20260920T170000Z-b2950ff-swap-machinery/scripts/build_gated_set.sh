#!/bin/bash
# C4 的碰撞体集合：standard(归一化0.05/cap42) 全量，
# 再把落定门禁拒收的 4 件分流到 thin_wall@0.01(cap150)。
# 这是「门禁 + 分流」协议的实际产物，用来验证它在成功率上是否真的有效。
set -u
pkill -9 -f libero_collision.py 2>/dev/null; sleep 2
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa OMP_NUM_THREADS=8
python /root/libero_swap.py restore >/dev/null
sed -i 's/^if os.environ.get("OMP_NUM_THREADS") != "1":/if False:/' /root/libero_collision.py

STAMP=$(date +%Y%m%d_%H%M%S)
echo "=== 1) standard cap42 全量"
sed -i 's/max_convex_hull=[0-9]*, mcts_max_depth=5,/max_convex_hull=42, mcts_max_depth=5,/' /root/libero_collision.py
python -u /root/libero_collision.py --objects all --threshold 0.05 \
  > /root/c4_std_$STAMP.log 2>&1
grep -E "凸包" /root/c4_std_$STAMP.log | grep -v CoACD | tail -20

echo "=== 2) 分流 thin_wall@0.01 cap150（落定门禁拒收的 4 件）"
sed -i 's/max_convex_hull=[0-9]*, mcts_max_depth=5,/max_convex_hull=150, mcts_max_depth=5,/' /root/libero_collision.py
python -u /root/libero_collision.py --objects butter,ketchup,cream_cheese,moka_pot \
  --threshold 0.01 > /root/c4_thin_$STAMP.log 2>&1
grep -E "凸包" /root/c4_thin_$STAMP.log | grep -v CoACD

sed -i 's/^if False:/if os.environ.get("OMP_NUM_THREADS") != "1":/' /root/libero_collision.py
sed -i 's/max_convex_hull=[0-9]*, mcts_max_depth=5,/max_convex_hull=42, mcts_max_depth=5,/' /root/libero_collision.py
echo "=== 3) 质量钉回"
python /root/preserve_mass.py 2>&1 | tail -2
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
