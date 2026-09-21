# -*- coding: utf-8 -*-
"""高清转台视频：原件与生成件并排旋转一圈。

评测 rollout 是 256x256（run_libero_eval 的 env_img_res 默认值），
放大后必然糊。要看清资产本身，转台比 rollout 合适：
分辨率自定、视角连续、两件严格同参。
"""
import glob, os, sys, tempfile, shutil
import numpy as np, trimesh, mujoco
import xml.etree.ElementTree as ET
import imageio.v2 as iio
sys.path.insert(0, "/root")
from libero_swap import object_dir, BACKUP
from hires_texture_cmp import orig_paths

W = H = 640
NFRAME = 72
OUT = "/root/turntable"
os.makedirs(OUT, exist_ok=True)


def build(obj_path, tex_path, work):
    m = trimesh.load(obj_path, force="mesh", process=False)
    m.export(os.path.join(work, "m.obj"))
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", {"meshdir": work, "texturedir": work})
    v = ET.SubElement(root, "visual")
    ET.SubElement(v, "global", {"offwidth": str(W), "offheight": str(H)})
    ET.SubElement(v, "headlight", {"ambient": "0.55 0.55 0.55",
                                   "diffuse": "0.55 0.55 0.55",
                                   "specular": "0.08 0.08 0.08"})
    a = ET.SubElement(root, "asset")
    ET.SubElement(a, "mesh", {"name": "m", "file": "m.obj"})
    ET.SubElement(a, "texture", {"name": "bg", "type": "skybox", "builtin": "flat",
                                 "rgb1": "1 1 1", "rgb2": "1 1 1",
                                 "width": "8", "height": "8"})
    geom = {"type": "mesh", "mesh": "m"}
    if tex_path and os.path.exists(tex_path):
        from PIL import Image
        Image.open(tex_path).convert("RGB").save(os.path.join(work, "tex.png"))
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
    return model, m


def frames(obj_path, tex_path):
    work = tempfile.mkdtemp(prefix="tt_")
    try:
        model, mesh = build(obj_path, tex_path, work)
        d = mujoco.MjData(model); mujoco.mj_forward(model, d)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = mesh.bounds.mean(axis=0)
        cam.distance = float(np.linalg.norm(mesh.extents)) * 1.9
        cam.elevation = -18
        out = []
        with mujoco.Renderer(model, H, W) as r:
            for i in range(NFRAME):
                cam.azimuth = 360.0 * i / NFRAME
                r.update_scene(d, camera=cam)
                out.append(r.render())
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    names = sys.argv[1:] or ["tomato_sauce", "milk", "basket", "moka_pot"]
    for name in names:
        op, otex = orig_paths(name)
        gp = f"/root/m1_painted/{name}/{name}_textured.obj"
        gtex = next((c for c in glob.glob(f"/root/m1_painted/{name}/*.jpg")
                     if "metallic" not in c and "roughness" not in c), None)
        if not op or not os.path.exists(gp):
            print(f"{name}: 缺产物，跳过"); continue
        fa, fb = frames(op, otex), frames(gp, gtex)
        merged = [np.concatenate([a, b], axis=1) for a, b in zip(fa, fb)]
        p = os.path.join(OUT, f"{name}_turntable.mp4")
        iio.mimwrite(p, merged, fps=18, quality=9)
        print(f"  {name}: {p}  {merged[0].shape[1]}x{merged[0].shape[0]}  "
              f"{len(merged)} 帧  {os.path.getsize(p)/1024:.0f} KB")


if __name__ == "__main__":
    main()
