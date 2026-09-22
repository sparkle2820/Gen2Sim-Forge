#!/bin/bash
# C8：原几何 + 生成贴图（UV 自洽）。碰撞体保持 LIBERO 原件。
#
# 与 C6 的差别：几何不动、碰撞体不动，只有贴图来自生成。
# 与 C2 的差别：C2 换碰撞体不换贴图；C8 换贴图不换碰撞体。
# 三者合起来可以把 C6 的 30 pp 拆成视觉域与几何/物理域。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa
python /root/libero_swap.py restore >/dev/null
LOG=/root/c8_build_$(date +%Y%m%d_%H%M%S).log
python -u - > "$LOG" 2>&1 <<'PY'
import glob, json, os, sys
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir
from msh_io import read_msh, write_msh
import libero_visual as LV
import xml.etree.ElementTree as ET
from PIL import Image
import numpy as np

BK = "/root/swap_backup_c8"
rec = []
for name in CATS:
    src = f"/root/m1_painted_orig/{name}/{name}_textured.obj"
    tex_src = next((c for c in glob.glob(f"/root/m1_painted_orig/{name}/*.jpg")
                    if "metallic" not in c and "roughness" not in c), None)
    if not os.path.exists(src) or not tex_src:
        print(f"{name}: 缺产物，跳过"); continue
    d = object_dir(name)
    xml = os.path.join(d, name + ".xml")
    root = ET.parse(xml).getroot()
    # 主 msh（体积最大的那个）——上色产物是整件，只能替主体
    plan = json.load(open("/root/multipart_plan.json", encoding="utf-8"))
    main_rel = plan[name]["main"] if name in plan else None
    if not main_rel:
        print(f"{name}: 无主体信息，跳过"); continue
    # 几何与贴图必须成对替换：上色产物的 UV 只对它自己的几何有效
    info = LV.replace_visual(src, os.path.join(d, main_rel),
                             per_axis=False, backup_dir=BK, max_faces=None)
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    if tex:
        Image.open(tex_src).convert("RGB").save(os.path.join(d, tex))
    print(f"{name:20s} {info['faces']:6d} 面  轴置换={info['axes_permuted']}  贴图={tex}",
          flush=True)
    rec.append(dict(obj=name, faces=info["faces"], texture=tex))
json.dump(rec, open("/root/c8_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"\n换入 {len(rec)}/18 件（碰撞体保持 LIBERO 原件）")
PY
grep -E "面  轴置换|换入|跳过" "$LOG"
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
