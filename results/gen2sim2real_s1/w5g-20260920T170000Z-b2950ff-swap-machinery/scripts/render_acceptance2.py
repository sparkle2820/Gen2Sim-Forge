# -*- coding: utf-8 -*-
"""验收图 v2：加俯视列。

v1 只有一个斜上方视角，4 面不透明侧壁围出的深腔在那个角度看不进去，
我因此把 basket 的内腔误读成顶盖、断言原碰撞体是实心方块——已收回。
容器类物体必须给俯视图，否则图会骗人。
"""
import glob, os, sys
import numpy as np, mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
W = H = 380
OUT = "/root/accept2"
os.makedirs(OUT, exist_ok=True)


def shot(xml, mode, elev=-22, azim=135):
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    if mode == "collision":
        for g in range(m.ngeom):
            if m.geom_group[g] == 0:
                m.geom_rgba[g] = (0.10, 1.00, 0.25, 1.0)
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1 if mode == "visual" else 0] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(m.ngeom):
        r = float(m.geom_rbound[g]) or 0.02
        lo = np.minimum(lo, m.geom_pos[g] - r); hi = np.maximum(hi, m.geom_pos[g] + r)
    ctr = (lo + hi) / 2; diag = float(np.linalg.norm(hi - lo)) or 0.2
    cam.lookat[:] = ctr
    cam.distance = diag * 1.75
    cam.azimuth = azim; cam.elevation = elev
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        return r.render()


def label(img, text, sub=""):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 32], fill=(20, 20, 20))
    dr.text((7, 5), text, fill=(255, 255, 255))
    if sub:
        dr.text((7, 18), sub, fill=(170, 220, 170))
    return im


COLS = 5
rows = []
for name in CATS:
    xml = os.path.join(object_dir(name), name + ".xml")
    old = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    if not os.path.exists(xml):
        continue
    try:
        imgs = [
            (shot(xml, "visual"), "visual mesh", name),
            (shot(old, "collision"), "ORIGINAL 3/4 view", ""),
            (shot(xml, "collision"), "NEW CoACD 3/4 view", ""),
            (shot(old, "collision", elev=-84), "ORIGINAL top-down", ""),
            (shot(xml, "collision", elev=-84), "NEW CoACD top-down", ""),
        ]
    except Exception as e:
        print(f"{name}: 渲染失败 {str(e)[:70]}"); continue
    mn = mujoco.MjModel.from_xml_path(xml); mo = mujoco.MjModel.from_xml_path(old)
    nn = int((mn.geom_group == 0).sum()); no = int((mo.geom_group == 0).sum())
    subs = [name, f"{no} primitives", f"{nn} hulls", f"{no} primitives", f"{nn} hulls"]
    row = Image.new("RGB", (W * COLS, H), (0, 0, 0))
    for i, ((img, title, _), sub) in enumerate(zip(imgs, subs)):
        row.paste(label(img, title, sub), (W * i, 0))
    p = os.path.join(OUT, f"{name}.png")
    row.save(p); rows.append(p)
    print(f"  {name:22s} 原 {no:3d} → 新 {nn:3d}", flush=True)

per = 9
for pi in range(0, len(rows), per):
    chunk = rows[pi:pi + per]
    sheet = Image.new("RGB", (W * COLS, H * len(chunk)), (0, 0, 0))
    for i, p in enumerate(chunk):
        sheet.paste(Image.open(p), (0, i * H))
    sp = os.path.join(OUT, f"sheet_{pi//per + 1}.png")
    sheet.save(sp); print("联络单:", sp, sheet.size)
