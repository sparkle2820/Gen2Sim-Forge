# -*- coding: utf-8 -*-
"""生成资产替换的验收图：原视觉 / 新视觉 / 新碰撞体，斜视 + 俯视。

带俯视列——本轮已经因为只看斜视角把 basket 的开口内腔误读成顶盖一次。
"""
import os, sys
import numpy as np, mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
BK = "/root/libero_asset_backup"
REL = "stable_hope_objects/tomato_sauce/tomato_sauce.xml"
NEW = os.path.join(ASSETS, REL)
OLD = os.path.join(BK, REL)
W = H = 420
OUT = "/root/accept_swap"; os.makedirs(OUT, exist_ok=True)


def shot(xml, mode, elev=-22):
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    if mode == "collision":
        for g in range(m.ngeom):
            if m.geom_group[g] == 0:
                m.geom_rgba[g] = (0.10, 1.00, 0.25, 1.0)
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0
    opt.geomgroup[1 if mode == "visual" else 0] = 1
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(m.ngeom):
        r = float(m.geom_rbound[g]) or 0.02
        lo = np.minimum(lo, m.geom_pos[g] - r); hi = np.maximum(hi, m.geom_pos[g] + r)
    cam.lookat[:] = (lo + hi) / 2
    cam.distance = float(np.linalg.norm(hi - lo)) * 1.8
    cam.azimuth = 135; cam.elevation = elev
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        return r.render()


def lab(img, t, s=""):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 32], fill=(20, 20, 20))
    dr.text((7, 5), t, fill=(255, 255, 255))
    if s: dr.text((7, 18), s, fill=(170, 220, 170))
    return im


panels = [
    (shot(OLD, "visual"), "ORIGINAL visual", "LIBERO tomato_sauce"),
    (shot(NEW, "visual"), "GENERATED visual", "Hunyuan3D 40k faces"),
    (shot(OLD, "collision"), "ORIGINAL collider", "24 primitives"),
    (shot(NEW, "collision"), "GENERATED collider", "27 CoACD hulls"),
    (shot(NEW, "visual", elev=-84), "GENERATED top-down", "visual"),
]
sheet = Image.new("RGB", (W * len(panels), H), (0, 0, 0))
for i, (img, t, s) in enumerate(panels):
    sheet.paste(lab(img, t, s), (W * i, 0))
p = os.path.join(OUT, "tomato_sauce_swap.png")
sheet.save(p)
print("写入", p, sheet.size)
