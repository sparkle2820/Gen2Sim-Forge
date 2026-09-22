#!/bin/bash
# C9：原几何 + 原贴图 + **box 碰撞体**（CoACD 凸包的 OBB）。
# 与 C2 严格单变量对照：同一套凸分解、同一参数，唯一差别是 mesh geom → box geom。
# 动机：LIBERO 原碰撞体是 542 box + 14 mesh，工厂产出全是 mesh；
# C2 的 30 pp 可能来自几何类型而非分解质量，这一条从没测过。
set -u
pkill -9 -f libero_collision.py 2>/dev/null; sleep 2
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa ALLOW_MT=1 OMP_NUM_THREADS=8
python /root/libero_swap.py restore >/dev/null
LOG=/root/c9_build_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
python -u /root/box_collider.py --objects all --threshold 0.05 > "$LOG" 2>&1
echo "退出码 $?"
grep -E "块凸包 →|box 总数|跳过" "$LOG" | grep -v CoACD
echo "=== 质量钉回"
python /root/preserve_mass.py 2>&1 | tail -2
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
