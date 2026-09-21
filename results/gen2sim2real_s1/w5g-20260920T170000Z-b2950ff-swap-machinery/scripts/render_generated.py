# -*- coding: utf-8 -*-
"""生成资产验收图：LIBERO 原件 + 三个 seed 并排。

三个 seed 并排是为了同时看两件事：生成件与原件像不像，以及 seed 之间差多少
（seed 是计划里的多样性轴之一，D11）。
生成件只有形状没有贴图（hy3d_gen 是 shape-only），统一渲成灰模；
原件带贴图，所以第一列是彩色——这个差异是口径不是缺陷。

相机对每件独立按包围盒定距，四列共用同一距离，尺度可比。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from msh_io import read_msh

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
W = H = 400
OUT = "/root/accept_gen"
os.makedirs(OUT, exist_ok=True)


def orig_mesh(name):
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    root = ET.parse(os.path.join(d, name + ".xml")).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") == "mesh" and g.get("group") == "1":
            ma = assets.get(g.get("mesh"))
            if ma is None: continue
            p = os.path.join(d, ma.get("file"))
            if not os.path.exists(p): continue
            mm = read_msh(p)
            t = trimesh.Trimesh(vertices=np.array(mm["vert"], float),
                                faces=np.array(mm["face"], int), process=False)
            t.apply_scale([float(x) for x in ma.get("scale", "1 1 1").split()])
            pieces.append(t)
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def shot(mesh, dist, rgba, work, elev=-22, az=135):
    """把一个 trimesh 渲成一张图，相机距离由调用方给定（四列共用）。"""
    p = os.path.join(work, "m.obj"); mesh.export(p)
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": work})
    ET.SubElement(m, "visual")
    a = ET.SubElement(m, "asset")
    ET.SubElement(a, "mesh", {"name": "m", "file": "m.obj"})
    ET.SubElement(a, "texture", {"name": "bg", "type": "skybox", "builtin": "flat",
                                 "rgb1": "1 1 1", "rgb2": "1 1 1",
                                 "width": "8", "height": "8"})
    wb = ET.SubElement(m, "worldbody")
    ET.SubElement(wb, "light", {"pos": "0.3 -0.3 0.6", "dir": "-0.3 0.3 -0.6",
                                "directional": "true", "diffuse": ".7 .7 .7"})
    b = ET.SubElement(wb, "body", {"pos": "0 0 0"})
    ET.SubElement(b, "geom", {"type": "mesh", "mesh": "m", "rgba": rgba})
    model = mujoco.MjModel.from_xml_string(ET.tostring(m, encoding="unicode"))
    d = mujoco.MjData(model); mujoco.mj_forward(model, d)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    c = mesh.bounds.mean(axis=0)
    cam.lookat[:] = c; cam.distance = dist
    cam.azimuth = az; cam.elevation = elev
    with mujoco.Renderer(model, H, W) as r:
        r.update_scene(d, camera=cam)
        return r.render()


def lab(img, t, s=""):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 30], fill=(20, 20, 20))
    dr.text((7, 4), t, fill=(255, 255, 255))
    if s: dr.text((7, 17), s, fill=(170, 220, 170))
    return im


def main():
    names = sorted({os.path.basename(os.path.dirname(p))
                    for p in glob.glob("/root/m1_slice/*/*.glb")})
    print("已生成的对象:", names)
    made = []
    for name in names:
        try:
            om = orig_mesh(name)
        except Exception as e:
            print(f"{name}: 原件读失败 {str(e)[:50]}"); continue
        # 生成件归一到原件包围盒（等比），四列同尺度
        gens = []
        for gp in sorted(glob.glob(f"/root/m1_slice/{name}/{name}_seed*.glb")):
            g = trimesh.load(gp, force="mesh", process=False)
            if len(g.faces) > 60000:
                g = g.simplify_quadric_decimation(face_count=60000)
            g.apply_translation(-g.bounds.mean(axis=0))
            s = float(np.min(np.asarray(om.extents) / np.asarray(g.extents)))
            g.apply_scale(s)
            g.apply_translation(om.bounds.mean(axis=0))
            gens.append((os.path.basename(gp).split("_seed")[1][:2], g))
        if not gens:
            continue
        dist = float(np.linalg.norm(om.extents)) * 1.9
        work = tempfile.mkdtemp(prefix="rg_")
        try:
            panels = [(shot(om, dist, "0.75 0.75 0.78 1", work), "LIBERO 原件",
                       f"{len(om.faces)} 面")]
            for sd, g in gens:
                panels.append((shot(g, dist, "0.35 0.72 0.95 1", work),
                               f"生成 seed{sd}", f"{len(g.faces)} 面(已抽稀显示)"))
        finally:
            shutil.rmtree(work, ignore_errors=True)
        sheet = Image.new("RGB", (W * len(panels), H), (0, 0, 0))
        for i, (img, t, s) in enumerate(panels):
            sheet.paste(lab(img, t, s), (W * i, 0))
        p = os.path.join(OUT, f"{name}.png"); sheet.save(p); made.append(p)
        print(f"  {name}: {len(gens)} 个 seed → {p}")
    if made:
        cols = Image.open(made[0]).size[0]
        sheet = Image.new("RGB", (cols, H * len(made)), (0, 0, 0))
        for i, p in enumerate(made):
            sheet.paste(Image.open(p), (0, i * H))
        sp = os.path.join(OUT, "sheet_generated.png"); sheet.save(sp)
        print("联络单:", sp, sheet.size)


if __name__ == "__main__":
    main()
