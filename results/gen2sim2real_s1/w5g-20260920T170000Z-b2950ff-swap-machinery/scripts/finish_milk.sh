#!/bin/bash
# milk 生成件的完整资产：视觉（抽稀+主轴对齐）+ 工厂碰撞体 + 质量钉回。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa OMP_NUM_THREADS=8
python /root/swap_milk.py || exit 1
sed -i 's/^if os.environ.get("OMP_NUM_THREADS") != "1":/if False:/' /root/libero_collision.py
L=/root/milk_collision_$(date +%Y%m%d_%H%M%S).log
python -u /root/libero_collision.py --objects milk --threshold 0.05 > "$L" 2>&1
echo "碰撞体退出码 $?"
grep -E "凸包" "$L" | grep -v CoACD
sed -i 's/^if False:/if os.environ.get("OMP_NUM_THREADS") != "1":/' /root/libero_collision.py
echo "=== 质量钉回"
python - <<'PY'
import sys, os
sys.path.insert(0, "/root"); sys.path.insert(0, "/root/cw_pipeline")
from libero_asset_mass import simulated_mass_kg
from preserve_mass import fix
A = "/root/openvla-oft/LIBERO/libero/libero/assets"
rel = "stable_hope_objects/milk/milk.xml"
tgt = simulated_mass_kg(os.path.join("/root/libero_asset_backup", rel))["mass_kg"]
got, _ = fix(os.path.join(A, rel), tgt)
print(f"  目标 {tgt:.5f} → {got:.5f} kg  残差 {abs(got/tgt-1)*100:.3f}%")
PY
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
