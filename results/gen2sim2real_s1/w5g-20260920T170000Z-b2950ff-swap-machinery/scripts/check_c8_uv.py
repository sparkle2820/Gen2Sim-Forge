# -*- coding: utf-8 -*-
"""C8 修正版验收：原件几何 + 纹理栈自展 UV 的贴图，是否自洽？

第一版把生成贴图贴到原件原 UV 上，结果彻底乱贴。修正版让纹理栈拿原件 obj
自己展 UV 再上色，理论上自洽——但这正是上一版栽过的地方，必须看图确认再跑评测。

四列：原几何+原贴图 / 原几何+生成贴图(C8修正) / 生成几何+生成贴图(C6) / C8 的几何与原件差异
"""
import glob, os, sys
import numpy as np, trimesh
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from hires_texture_cmp import render_obj, orig_paths, W, H

OUT = "/root/c8_verify"; os.makedirs(OUT, exist_ok=True)


def lab(img, t, s=""):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 56], fill=(18, 18, 18))
    dr.text((14, 10), t, fill=(255, 255, 255))
    if s: dr.text((14, 32), s, fill=(170, 220, 170))
    return im


print(f"{'对象':18s} {'原件面数':>9s} {'C8面数':>9s} {'面数比':>7s} {'包围盒相对差':>12s}")
for name in (sys.argv[1:] or ["tomato_sauce", "milk", "basket", "moka_pot"]):
    o_obj, o_tex = orig_paths(name)
    c_obj = f"/root/m1_painted_orig/{name}/{name}_textured.obj"
    c_tex = next((c for c in glob.glob(f"/root/m1_painted_orig/{name}/*.jpg")
                  if "metallic" not in c and "roughness" not in c), None)
    g_obj = f"/root/m1_painted/{name}/{name}_textured.obj"
    g_tex = next((c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
                  if "metallic" not in c and "roughness" not in c), None)
    if not o_obj or not os.path.exists(c_obj):
        print(f"{name}: 缺产物"); continue
    om = trimesh.load(o_obj, force="mesh", process=False)
    cm = trimesh.load(c_obj, force="mesh", process=False)
    d = np.abs(np.asarray(cm.extents) - np.asarray(om.extents)) / \
        np.maximum(np.asarray(om.extents), 1e-9)
    print(f"{name:18s} {len(om.faces):9d} {len(cm.faces):9d} "
          f"{len(cm.faces)/max(len(om.faces),1):7.2f} {d.max()*100:11.2f}%")
    panels = [
        (render_obj(o_obj, o_tex), "原几何 + 原贴图", "baseline"),
        (render_obj(c_obj, c_tex), "原几何 + 生成贴图", "C8 修正版"),
    ]
    if os.path.exists(g_obj):
        panels.append((render_obj(g_obj, g_tex), "生成几何 + 生成贴图", "C6"))
    sheet = Image.new("RGB", (W * len(panels), H), (0, 0, 0))
    for i, (img, t, s) in enumerate(panels):
        sheet.paste(lab(img, f"{name}  {t}", s), (W * i, 0))
    sheet.save(os.path.join(OUT, f"{name}_c8verify.png"))
print("图写入 /root/c8_verify/")
