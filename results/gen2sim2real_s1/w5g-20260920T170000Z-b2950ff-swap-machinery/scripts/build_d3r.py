#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D3r：D3a 的同 6 件全量生成件，只把「摆放」换成 §52 的新口径。

与 D3a 唯一的差别在视觉写入这一步：
  D3a：align_axes（包围盒排序）→ 各 msh 分别等比装箱；多部件每个 msh 各塞一个整件。
  D3r：upright（生成器 +y 朝上）→ register_pose（对原件配偏航 + 包围盒内平移）
       → 整件只写进第一个视觉 msh，按并集包围盒装；其余视觉 geom 删掉（只影响 moka_pot）。
生成网格、抽稀、贴图、碰撞体档位（standard，单线程）、质量钉回全部与 D3a 相同。

--src-dir 对象=目录：该对象改用别处的生成产物（D3h 用它换入 az125 的杯子，§55）。
不给时行为与 D3r 完全相同。
"""
import os, sys, glob, json, time, argparse
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="d3r")
ap.add_argument("--src-dir", action="append", default=[], help="对象=产物根目录")
ap.add_argument("--generator", default="hunyuan3d-2.1", help="决定上轴约定，见 LV.UP_CONVENTION（D3s 用 seed3d-2.0，§57）")
ap.add_argument("--legacy-uv", action="store_true", help="旧贴图写法（V 不翻、接缝焊死，§58）；只为复现 D3r/D3h")
a = ap.parse_args()
ROOTS = dict(s.split("=", 1) for s in a.src_dir)

SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
BK = f"/root/swap_backup_{a.tag}"
print(f"{a.tag} 子集（与 D2a / D3a 同）:", ", ".join(SUB), " 改源:", ROOTS or "无")

rec = []
for name in SUB:
    gen_dir = f"{ROOTS.get(name, '/root/m1_painted')}/{name}"
    src = f"{gen_dir}/{name}_textured.obj"
    if not os.path.exists(src):
        print(f"{name}: 缺生成产物，跳过"); continue
    d = object_dir(name)
    xml = os.path.join(d, name + ".xml")
    t0 = time.time()
    info = LV.replace_object_visual(xml, src, generator=a.generator, uv_fix=not a.legacy_uv, backup_dir=BK)
    info["src"] = src
    # 贴图：与 D3a 完全相同的规则（主 XML 的第一张贴图换成生成贴图）
    root = ET.parse(xml).getroot()
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    tex_swapped = False
    if tex:
        cand = [c for c in glob.glob(f"{gen_dir}/*.jpg")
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
    print(f"  {name:18s} 偏航 {info['yaw']:3d}°{'(不定)' if info['flat'] else '      '} "
          f"平移 {[round(x, 4) for x in info['offset']]}  Chamfer {info['score']:.4f}"
          f"（最差偏航 {info['worst']:.4f}）  删 geom {info['removed_geoms'] or '无'}  "
          f"贴图={'换' if tex_swapped else '留'}  {time.time()-t0:.1f}s", flush=True)
    rec.append(dict(obj=name, texture_swapped=tex_swapped, **info))
json.dump(rec, open(f"/root/{a.tag}_swap_ledger.json", "w"), indent=1, ensure_ascii=False)
print(f"\n换入 {len(rec)}/{len(SUB)} 件")
