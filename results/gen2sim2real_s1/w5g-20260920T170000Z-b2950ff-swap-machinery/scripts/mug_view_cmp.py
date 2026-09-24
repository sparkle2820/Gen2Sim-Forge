#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读：az035 与 az125 两种输入图生成的杯子，各按 §52 新口径摆放后与原件比。

杯把在不在：看偏航曲线是否不再平坦（有把手偏航才分得出）与 Chamfer 是否下降；
另画俯视/侧视叠加（灰=原件，红=az035，蓝=az125）。
"""
import os, sys, json
import numpy as np, trimesh
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
import libero_visual as LV
from libero_swap import object_dir, ASSETS, BACKUP
from msh_io import read_msh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = {"035": "/root/m1_painted/{0}/{0}_textured.obj",
       "125": "/root/m1_az125_painted/{0}/{0}_textured.obj"}
rows = []
fig, axs = plt.subplots(2, 2, figsize=(7, 7))
for r, name in enumerate(["red_coffee_mug", "white_yellow_mug"]):
    bxml = os.path.join(BACKUP, os.path.relpath(os.path.join(object_dir(name), name + ".xml"), ASSETS))
    rel = [m.get("file") for m in ET.parse(bxml).getroot().iter("mesh") if m.get("file", "").endswith(".msh")][0]
    o = read_msh(os.path.join(os.path.dirname(bxml), rel))
    ref = trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False)
    O = np.asarray(trimesh.sample.sample_surface(ref, 4000, seed=1)[0])
    ext, ctr = ref.extents, ref.bounds.mean(0)
    for c, (i, j) in enumerate([(0, 1), (0, 2)]):
        axs[r, c].scatter(O[::2, i], O[::2, j], s=0.3, c="0.6")
    for view, col in (("035", "tab:red"), ("125", "tab:blue")):
        src = trimesh.load(SRC[view].format(name), force="mesh", process=False)
        src, _ = LV.decimate(src, LV.MAX_FACES)
        src = LV.upright(src)
        reg = LV.register_pose(src, ref)
        m = src.copy(); T = np.eye(4); T[:3, :3] = LV._yaw(reg["yaw"]); m.apply_transform(T)
        m = LV.normalize_to(m, ext, per_axis=False); m.apply_translation(ctr + np.asarray(reg["offset"]))
        P = np.asarray(trimesh.sample.sample_surface(m, 4000, seed=0)[0])
        print(f"{name:18s} az{view}: 偏航 {reg['yaw']:3d}°  Chamfer {reg['score']:.4f}  "
              f"最差偏航 {reg['worst']:.4f}  {'平坦(偏航不定)' if reg['flat'] else '偏航可定'}")
        rows.append(dict(obj=name, view=view, **reg))
        for c, (i, j) in enumerate([(0, 1), (0, 2)]):
            axs[r, c].scatter(P[::2, i], P[::2, j], s=0.3, c=col, alpha=0.45)
    for c in range(2):
        axs[r, c].set_aspect("equal"); axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
    axs[r, 0].set_ylabel(name, fontsize=8)
axs[0, 0].set_title("top x-y"); axs[0, 1].set_title("side x-z")
fig.suptitle("grey = original, red = generated from az035, blue = from az125 (both re-posed)", fontsize=9)
fig.tight_layout(); fig.savefig("/root/fig_mug_view_cmp.png", dpi=110)
json.dump(rows, open("/root/mug_view_cmp.json", "w"), indent=1)
