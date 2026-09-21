#!/bin/bash
# 把 18 件生成资产（视觉+贴图+碰撞体+质量）全部换进 LIBERO，供 C6 全量评测。
# 这是主张 B 的第一个真实测量：整套原资产 vs 整套生成资产。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa OMP_NUM_THREADS=8
python /root/libero_swap.py restore >/dev/null
LOG=/root/c6_build_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
python -u - > "$LOG" 2>&1 <<'PY'
import glob, json, os, sys, time
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import CATS, object_dir
from msh_io import read_msh
import xml.etree.ElementTree as ET
import numpy as np

BK = "/root/swap_backup_c6"
rec = []
for name in CATS:
    src = f"/root/m1_painted/{name}/{name}_textured.obj"
    if not os.path.exists(src):
        print(f"{name}: 缺贴图产物，跳过"); continue
    d = object_dir(name)
    # 该对象主 XML 引用的全部 visual msh，逐个替换
    xml = os.path.join(d, name + ".xml")
    root = ET.parse(xml).getroot()
    msh_files = [m.get("file") for m in root.iter("mesh")
                 if (m.get("file") or "").endswith(".msh")]
    if not msh_files:
        print(f"{name}: 无 msh 引用，跳过"); continue
    t0 = time.time()
    infos = []
    for rel in msh_files:
        tgt = os.path.join(d, rel)
        if not os.path.exists(tgt):
            continue
        infos.append(LV.replace_visual(src, tgt, per_axis=False, backup_dir=BK))
    # 贴图
    tex = None
    for t in root.iter("texture"):
        if t.get("file"):
            tex = t.get("file"); break
    if tex:
        cand = glob.glob(f"/root/m1_painted/{name}/*.jpg")
        cand = [c for c in cand if "metallic" not in c and "roughness" not in c]
        if cand:
            from PIL import Image
            os.makedirs(BK, exist_ok=True)
            dst = os.path.join(d, tex)
            b = os.path.join(BK, f"{name}__{tex}")
            if os.path.exists(dst) and not os.path.exists(b):
                import shutil; shutil.copy2(dst, b)
            Image.open(cand[0]).save(dst)
    dt = time.time() - t0
    i0 = infos[0] if infos else {}
    print(f"{name:20s} {len(msh_files)} 个 msh  "
          f"{i0.get('faces_before_decimation',0)}→{i0.get('faces',0)} 面  "
          f"轴置换={i0.get('axes_permuted')}  {dt:.2f} s", flush=True)
    rec.append(dict(obj=name, msh=len(msh_files), **{k: i0.get(k) for k in
               ("faces", "faces_before_decimation", "axes_permuted")}))
json.dump(rec, open("/root/c6_swap_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"\n换入 {len(rec)}/18 件")
PY
grep -E "个 msh|换入|跳过" "$LOG"
echo "=== 碰撞体（standard 全量）"
sed -i 's/^if os.environ.get("OMP_NUM_THREADS") != "1":/if False:/' /root/libero_collision.py
CL=/root/c6_collision_$(date +%Y%m%d_%H%M%S).log
python -u /root/libero_collision.py --objects all --threshold 0.05 > "$CL" 2>&1
echo "碰撞体退出码 $?"
grep -E "凸包总数" "$CL"
sed -i 's/^if False:/if os.environ.get("OMP_NUM_THREADS") != "1":/' /root/libero_collision.py
echo "=== 质量钉回"
python /root/preserve_mass.py 2>&1 | tail -2
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
