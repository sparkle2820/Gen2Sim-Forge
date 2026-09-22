#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3a：把 D2a 的那 6 件换成**全量生成件**（几何 + 贴图 + 碰撞）。

与 D2a 的关系：同样 6 件、同样的场景件数分布，
D2a 只换碰撞体、D3a 换全量 ⇒ 二者之差就是几何+贴图的贡献。
与 C6 的关系：C6 是 18 件全量，D3a 是 6 件全量 ⇒ 检验全量件的代价是否也按件累积。

替换逻辑照搬 C6 的构建器（逐个替换该对象主 XML 引用的全部 visual msh，
再换共用贴图），**但不关掉 OMP_NUM_THREADS 守卫**——
C6/C2 当时为省时用了 8 线程并 sed 掉守卫，本脚本坚持单线程。
"""
import os, sys, glob, json, time
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
BK = "/root/swap_backup_d3a"
print("D3a 子集（与 D2a 同）:", ", ".join(SUB))

rec = []
for name in SUB:
    src = f"/root/m1_painted/{name}/{name}_textured.obj"
    if not os.path.exists(src):
        print(f"{name}: 缺生成产物，跳过"); continue
    d = object_dir(name)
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
        if os.path.exists(tgt):
            infos.append(LV.replace_visual(src, tgt, per_axis=False, backup_dir=BK))
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    tex_swapped = False
    if tex:
        cand = [c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
                if "metallic" not in c and "roughness" not in c]
        if cand:
            from PIL import Image
            import shutil
            os.makedirs(BK, exist_ok=True)
            dst = os.path.join(d, tex)
            b = os.path.join(BK, f"{name}__{os.path.basename(tex)}")
            if os.path.exists(dst) and not os.path.exists(b):
                shutil.copy2(dst, b)
            Image.open(cand[0]).save(dst)
            tex_swapped = True
    i0 = infos[0] if infos else {}
    print(f"  {name:22s} {len(msh_files)} 个 msh  "
          f"{i0.get('faces_before_decimation',0)}→{i0.get('faces',0)} 面  "
          f"贴图={'换' if tex_swapped else '留'}  {time.time()-t0:.1f}s", flush=True)
    rec.append(dict(obj=name, n_msh=len(msh_files), texture_swapped=tex_swapped,
                    faces=i0.get("faces"), axes_permuted=i0.get("axes_permuted")))
json.dump(rec, open("/root/d3a_swap_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"\n换入 {len(rec)}/{len(SUB)} 件")
