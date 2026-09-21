# -*- coding: utf-8 -*-
"""高仰角输入 vs 斜视输入：开口容器是否被生成成开口的？

五列：LIBERO 原件 / 斜视输入图 / 斜视生成件 / 高仰角输入图 / 高仰角生成件。
生成件用**俯视**渲——本轮已经因为只看斜视角把开口内腔误读成顶盖一次。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from msh_io import read_msh
from render_generated import orig_mesh, shot, lab, W, H

OUT = "/root/accept_top"; os.makedirs(OUT, exist_ok=True)


def fit(g, om):
    g = g.copy()
    if len(g.faces) > 60000:
        g = g.simplify_quadric_decimation(face_count=60000)
    g.apply_translation(-g.bounds.mean(axis=0))
    g.apply_scale(float(np.min(np.asarray(om.extents) / np.asarray(g.extents))))
    g.apply_translation(om.bounds.mean(axis=0))
    return g


for name in ("basket", "akita_black_bowl"):
    om = orig_mesh(name)
    dist = float(np.linalg.norm(om.extents)) * 1.9
    side = sorted(glob.glob(f"/root/m1_slice/{name}/{name}_seed42.glb"))
    top = sorted(glob.glob(f"/root/m1_top/{name}/{name}_seed42.glb"))
    if not (side and top):
        print(f"{name}: 缺产物"); continue
    gs, gt = fit(trimesh.load(side[0], force="mesh", process=False), om), \
             fit(trimesh.load(top[0], force="mesh", process=False), om)
    work = tempfile.mkdtemp(prefix="tv_")
    try:
        panels = [
            (shot(om, dist, "0.75 0.75 0.78 1", work, elev=-70), "ORIGINAL top-down",
             f"{len(om.faces)} faces"),
            (shot(gs, dist, "0.35 0.72 0.95 1", work, elev=-70),
             "GEN from 25deg input", "top-down view"),
            (shot(gt, dist, "0.95 0.6 0.25 1", work, elev=-70),
             "GEN from 60deg input", "top-down view"),
            (shot(om, dist, "0.75 0.75 0.78 1", work), "ORIGINAL 3/4", ""),
            (shot(gs, dist, "0.35 0.72 0.95 1", work), "GEN 25deg 3/4", ""),
            (shot(gt, dist, "0.95 0.6 0.25 1", work), "GEN 60deg 3/4", ""),
        ]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    sheet = Image.new("RGB", (W * len(panels), H), (0, 0, 0))
    for i, (img, t, s) in enumerate(panels):
        sheet.paste(lab(img, t, s), (W * i, 0))
    p = os.path.join(OUT, f"{name}_topcmp.png"); sheet.save(p)
    print("写入", p, sheet.size)
