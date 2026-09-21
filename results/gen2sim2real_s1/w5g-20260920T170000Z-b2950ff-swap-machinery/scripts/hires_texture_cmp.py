# -*- coding: utf-8 -*-
"""高清带贴图对照：LIBERO 原件 vs Hunyuan3D 生成件。

用户反馈两点：视频糊（评测渲染本来就是 256），以及分不清纹理缺陷是生成质量问题
还是刻意做的同物变种。**不是变种**——每件都是把原件渲成图、喂给生成器重建同一个物体。
这张图就是用来判断这一点的：同一视角、同一光照、1024 px、带真实贴图。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
W = H = 1024
OUT = "/root/hires_cmp"
os.makedirs(OUT, exist_ok=True)


def render_obj(obj_path, tex_path, dist_scale=1.9, elev=-20, az=135):
    """渲一个带贴图的 obj。贴图路径为空则渲成灰模。"""
    work = tempfile.mkdtemp(prefix="hi_")
    try:
        m = trimesh.load(obj_path, force="mesh", process=False)
        p = os.path.join(work, "m.obj")
        m.export(p)
        if tex_path and os.path.exists(tex_path):
            shutil.copy(tex_path, os.path.join(work, "tex.png"))
        root = ET.Element("mujoco")
        ET.SubElement(root, "compiler", {"meshdir": work, "texturedir": work})
        v = ET.SubElement(root, "visual")
        ET.SubElement(v, "global", {"offwidth": str(W), "offheight": str(H)})
        ET.SubElement(v, "headlight", {"ambient": "0.55 0.55 0.55",
                                       "diffuse": "0.55 0.55 0.55",
                                       "specular": "0.08 0.08 0.08"})
        a = ET.SubElement(root, "asset")
        ET.SubElement(a, "mesh", {"name": "m", "file": "m.obj"})
        ET.SubElement(a, "texture", {"name": "bg", "type": "skybox",
                                     "builtin": "flat", "rgb1": "1 1 1",
                                     "rgb2": "1 1 1", "width": "8", "height": "8"})
        geom = {"type": "mesh", "mesh": "m"}
        if tex_path and os.path.exists(tex_path):
            ET.SubElement(a, "texture", {"name": "t", "type": "2d", "file": "tex.png"})
            ET.SubElement(a, "material", {"name": "mat", "texture": "t",
                                          "specular": "0.12", "shininess": "0.12"})
            geom["material"] = "mat"
        else:
            geom["rgba"] = "0.75 0.75 0.78 1"
        wb = ET.SubElement(root, "worldbody")
        ET.SubElement(wb, "light", {"pos": "0.4 -0.4 0.8", "dir": "-0.4 0.4 -0.8",
                                    "directional": "true", "diffuse": "0.6 0.6 0.6"})
        b = ET.SubElement(wb, "body", {"pos": "0 0 0"})
        ET.SubElement(b, "geom", geom)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mujoco.MjData(model); mujoco.mj_forward(model, d)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = m.bounds.mean(axis=0)
        cam.distance = float(np.linalg.norm(m.extents)) * dist_scale
        cam.azimuth = az; cam.elevation = elev
        with mujoco.Renderer(model, H, W) as r:
            r.update_scene(d, camera=cam)
            return r.render()
    finally:
        shutil.rmtree(work, ignore_errors=True)


def orig_paths(name):
    """原件的 obj 与贴图。MJCF 引用的是 msh，但同目录通常有同名 obj。"""
    d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
    root = ET.parse(os.path.join(d, name + ".xml")).getroot()
    tex = next((t.get("file") for t in root.iter("texture") if t.get("file")), None)
    objs = [p for p in glob.glob(os.path.join(d, "*.obj"))
            if not os.path.basename(p).endswith("_col.obj")]
    if not objs:
        return None, None
    objs.sort(key=lambda p: -os.path.getsize(p))
    return objs[0], (os.path.join(d, tex) if tex else None)


def lab(img, t, s=""):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 56], fill=(18, 18, 18))
    dr.text((14, 10), t, fill=(255, 255, 255))
    if s: dr.text((14, 32), s, fill=(170, 220, 170))
    return im


def main():
    names = sys.argv[1:] or ["tomato_sauce", "milk", "moka_pot", "basket"]
    for name in names:
        op, otex = orig_paths(name)
        gp = f"/root/m1_painted/{name}/{name}_textured.obj"
        gtex = None
        for c in glob.glob(f"/root/m1_painted/{name}/*.jpg"):
            if "metallic" not in c and "roughness" not in c:
                gtex = c; break
        if not op or not os.path.exists(gp):
            print(f"{name}: 缺产物，跳过"); continue
        a = render_obj(op, otex)
        b = render_obj(gp, gtex)
        sheet = Image.new("RGB", (W * 2, H), (0, 0, 0))
        sheet.paste(lab(a, f"{name}  LIBERO ORIGINAL", "original texture"), (0, 0))
        sheet.paste(lab(b, f"{name}  HUNYUAN3D GENERATED",
                        "generated geometry + generated texture"), (W, 0))
        p = os.path.join(OUT, f"{name}_hires.png")
        sheet.save(p)
        print(f"  {name}: {p}  {sheet.size}")


if __name__ == "__main__":
    main()
