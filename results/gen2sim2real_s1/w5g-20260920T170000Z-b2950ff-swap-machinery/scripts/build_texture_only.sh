#!/bin/bash
# C8：原几何 + 生成贴图。唯一变量是贴图。
#
# C6 把几何与贴图一起换了，跌幅 30 pp 里两者的贡献分不开。
# 1024px 对照显示贴图退化很明显（文字烂成无意义笔画）而几何相对保真，
# 所以先单独测贴图这一侧——若 C8 已接近 C6，说明跌幅主要来自视觉域。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa
python /root/libero_swap.py restore >/dev/null
echo "=== 恢复后核验（应 0 不一致）"
python - <<'PY'
import glob, os, sys
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
A = "/root/openvla-oft/LIBERO/libero/libero/assets"
bad = n = 0
for name in CATS:
    d = object_dir(name); b = os.path.join(BACKUP, os.path.relpath(d, A))
    for pat in ("*.xml", "visual/*.msh", "*.png", "*.jpg"):
        for src in glob.glob(os.path.join(b, pat)):
            dst = os.path.join(d, os.path.relpath(src, b)); n += 1
            if not os.path.exists(dst) or open(src,"rb").read() != open(dst,"rb").read():
                bad += 1
print(f"  {n} 个文件，不一致 {bad}")
PY
echo "=== 只换贴图（几何不动）"
python - <<'PY'
import glob, json, os, sys
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir
import xml.etree.ElementTree as ET
from PIL import Image

rec = []
for name in CATS:
    d = object_dir(name)
    xml = os.path.join(d, name + ".xml")
    if not os.path.exists(xml):
        continue
    root = ET.parse(xml).getroot()
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    cand = [c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
            if "metallic" not in c and "roughness" not in c]
    if not tex or not cand:
        print(f"  {name:20s} 缺贴图或无生成贴图，跳过"); continue
    dst = os.path.join(d, tex)
    src_im = Image.open(cand[0]).convert("RGB")
    old_size = Image.open(dst).size
    # 保持原贴图分辨率：换的是内容不是尺寸，避免把分辨率也变成一个变量
    src_im.resize(old_size, Image.LANCZOS).save(dst)
    print(f"  {name:20s} {tex:28s} {old_size[0]}x{old_size[1]} ← 生成贴图")
    rec.append(dict(obj=name, texture=tex, size=list(old_size)))
json.dump(rec, open("/root/c8_texture_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"换入贴图 {len(rec)}/18 件（几何与碰撞体全部保持 LIBERO 原件）")
PY
echo "=== 加载自检"
python /root/mj_load_check.py 2>&1 | tail -2
