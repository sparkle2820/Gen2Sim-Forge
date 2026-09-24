#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只读：把当前（已替换）的 6 件与原件按生成器输入图的相机渲出来并排，看贴图与朝向。

列：原件 az035 | 替换后 az035 | 原件 az125 | 替换后 az125。相机距离取输入图清单里的值，
所以「原件」列应与生成器当初看到的输入图一致。用法：python render_swapped.py <标签>
"""
import os, sys, json
import numpy as np
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from render_inputs_v2 import framed_xml
from libero_swap import object_dir, ASSETS, BACKUP

TAG = sys.argv[1] if len(sys.argv) > 1 else "swap"
SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
MAN = json.load(open("/root/gen_inputs_v3/manifest.json"))
R = 256


def shot(xml, az, dist):
    m = mujoco.MjModel.from_xml_string(framed_xml(xml, R))
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_group[g] == 1:
            p, r = np.array(d.geom_xpos[g]), float(m.geom_rbound[g])
            lo, hi = np.minimum(lo, p - r), np.maximum(hi, p + r)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (lo + hi) / 2; cam.distance = dist; cam.azimuth = az; cam.elevation = -25
    with mujoco.Renderer(m, R, R) as rr:
        rr.update_scene(d, camera=cam, scene_option=opt)
        return Image.fromarray(rr.render())


G = Image.new("RGB", (R * 4, R * len(SUB)), "white")
for i, name in enumerate(SUB):
    xml = os.path.join(object_dir(name), name + ".xml")
    bxml = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    dist = MAN[name]["views"][0]["camera_distance_m"]
    for j, (x, az) in enumerate([(bxml, 35), (xml, 35), (bxml, 125), (xml, 125)]):
        im = shot(x, az, dist)
        ImageDraw.Draw(im).text((4, 4), f"{name} {'orig' if x == bxml else TAG} az{az:03d}", fill=(0, 0, 0))
        G.paste(im, (j * R, i * R))
G.save(f"/root/render_{TAG}.png"); print(f"写出 /root/render_{TAG}.png")
