# -*- coding: utf-8 -*-
"""C8 的前置检查：生成贴图贴到原几何上，UV 对不对得上？

Hunyuan3D 自己做 UV 展开，LIBERO 原件有自己的 UV。把生成贴图贴到原几何的原 UV 上，
采样位置就是错的——出来的是「乱贴」而不是「生成质量的贴图」。
若确实乱贴，C8 测到的就不是视觉保真度，这一轮的解释会完全跑偏。

渲三列：原几何+原贴图 / 原几何+生成贴图（C8 当前状态）/ 生成几何+生成贴图（C6）。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from hires_texture_cmp import render_obj, W, H

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
OUT = "/root/c8_uvcheck"; os.makedirs(OUT, exist_ok=True)


def paths(name, from_backup):
    base = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS)) \
        if from_backup else object_dir(name)
    root = ET.parse(os.path.join(base, name + ".xml")).getroot()
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    objs = [p for p in glob.glob(os.path.join(base, "*.obj"))
            if not os.path.basename(p).endswith("_col.obj")]
    objs.sort(key=lambda p: -os.path.getsize(p))
    return (objs[0] if objs else None), (os.path.join(base, tex) if tex else None)


def lab(img, t, s=""):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 56], fill=(18, 18, 18))
    dr.text((14, 10), t, fill=(255, 255, 255))
    if s: dr.text((14, 32), s, fill=(170, 220, 170))
    return im


for name in (sys.argv[1:] or ["tomato_sauce", "milk"]):
    o_obj, o_tex = paths(name, True)      # 备份＝原贴图
    _,     c_tex = paths(name, False)     # 现场＝生成贴图（已换入）
    g_obj = f"/root/m1_painted/{name}/{name}_textured.obj"
    g_tex = next((c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
                  if "metallic" not in c and "roughness" not in c), None)
    if not o_obj:
        print(f"{name}: 无 obj，跳过"); continue
    panels = [
        (render_obj(o_obj, o_tex), "原几何 + 原贴图", "LIBERO baseline"),
        (render_obj(o_obj, c_tex), "原几何 + 生成贴图", "C8 当前状态"),
    ]
    if os.path.exists(g_obj):
        panels.append((render_obj(g_obj, g_tex), "生成几何 + 生成贴图", "C6"))
    sheet = Image.new("RGB", (W * len(panels), H), (0, 0, 0))
    for i, (img, t, s) in enumerate(panels):
        sheet.paste(lab(img, f"{name}  {t}", s), (W * i, 0))
    p = os.path.join(OUT, f"{name}_uvcheck.png"); sheet.save(p)
    print(f"  {name}: {p}  {sheet.size}")
