#!/bin/bash
# C7 的资产集：与 C6 唯一的差别是**多部件对象只换主体**。
# C6 里 wine_bottle 的 3 个 msh、moka_pot 的 2 个都被同一个生成件覆盖，
# 瓶塞位置多出一整个瓶子。带柄多孔类在 C6 里 0/6，这是可直接消除的一个原因。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa OMP_NUM_THREADS=8
python /root/libero_swap.py restore >/dev/null
LOG=/root/c7_build_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
python -u - > "$LOG" 2>&1 <<'PY'
import glob, json, os, shutil, sys, time
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import CATS, object_dir
import xml.etree.ElementTree as ET
from PIL import Image

plan = json.load(open("/root/multipart_plan.json", encoding="utf-8"))
BK = "/root/swap_backup_c7"
rec = []
for name in CATS:
    src = f"/root/m1_painted/{name}/{name}_textured.obj"
    if not os.path.exists(src) or name not in plan:
        print(f"{name}: 缺产物或无计划，跳过"); continue
    d = object_dir(name)
    main_rel = plan[name]["main"]
    others = plan[name]["others"]
    t0 = time.time()
    info = LV.replace_visual(src, os.path.join(d, main_rel),
                             per_axis=False, backup_dir=BK)
    # 贴图只在单部件时替换：多部件对象的其余部件仍用原贴图，
    # 换掉共用贴图会让保留的部件也变色。
    tex_swapped = False
    if not others:
        root = ET.parse(os.path.join(d, name + ".xml")).getroot()
        tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
        cand = [c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
                if "metallic" not in c and "roughness" not in c]
        if tex and cand:
            os.makedirs(BK, exist_ok=True)
            dst = os.path.join(d, tex)
            Image.open(cand[0]).save(dst)
            tex_swapped = True
    dt = time.time() - t0
    print(f"{name:20s} 主体={os.path.basename(main_rel):32s} "
          f"保留 {len(others)} 个  贴图={'换' if tex_swapped else '留'}  {dt:.2f} s",
          flush=True)
    rec.append(dict(obj=name, main=main_rel, kept=len(others),
                    texture_swapped=tex_swapped, **{k: info.get(k) for k in
                    ("faces", "axes_permuted")}))
json.dump(rec, open("/root/c7_swap_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"\n换入 {len(rec)}/18 件；多部件保留原件的: "
      f"{[r['obj'] for r in rec if r['kept']]}")
PY
grep -E "主体=|换入|跳过" "$LOG"
echo "=== 碰撞体"
sed -i 's/^if os.environ.get("OMP_NUM_THREADS") != "1":/if False:/' /root/libero_collision.py
CL=/root/c7_collision_$(date +%Y%m%d_%H%M%S).log
python -u /root/libero_collision.py --objects all --threshold 0.05 > "$CL" 2>&1
echo "退出码 $?"; grep -E "凸包总数" "$CL"
sed -i 's/^if False:/if os.environ.get("OMP_NUM_THREADS") != "1":/' /root/libero_collision.py
echo "=== 质量钉回"; python /root/preserve_mass.py 2>&1 | tail -2
echo "=== 加载自检"; python /root/mj_load_check.py 2>&1 | tail -2
