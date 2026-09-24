# 只读冒烟：在资产副本上换视觉 + 贴图，渲染看贴图是否正常。不碰 LIBERO 资产目录。
import os, sys, shutil, glob
import numpy as np, trimesh
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
import libero_visual as LV
from render_inputs_v2 import framed_xml
from libero_swap import object_dir
import xml.etree.ElementTree as ET
MAN = __import__("json").load(open("/root/gen_inputs_v3/manifest.json"))
R = 256
def shot(xml, az, dist):
    m = mujoco.MjModel.from_xml_string(framed_xml(xml, R)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_group[g] == 1:
            p, r = np.array(d.geom_xpos[g]), float(m.geom_rbound[g]); lo, hi = np.minimum(lo, p-r), np.maximum(hi, p+r)
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (lo+hi)/2; cam.distance = dist; cam.azimuth = az; cam.elevation = -25
    with mujoco.Renderer(m, R, R) as rr:
        rr.update_scene(d, camera=cam, scene_option=opt); return Image.fromarray(rr.render())
rows = []
for name, gen, src_dir in [("red_coffee_mug", "seed3d-2.0", "/root/seed3d_d3s_painted"),
                           ("red_coffee_mug", "hunyuan3d-2.1", "/root/m1_az125_painted"),
                           ("akita_black_bowl", "seed3d-2.0", "/root/seed3d_d3s_painted")]:
    dst = f"/root/tex_smoke/{gen}_{name}"; shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(object_dir(name), dst)
    src = f"{src_dir}/{name}/{name}_textured.obj"
    m = trimesh.load(src, force="mesh", process=False)
    uv = getattr(m.visual, "uv", None)
    print(f"{gen:14s} {name}: {len(m.faces)} 面, UV {'有' if uv is not None and len(uv) == len(m.vertices) else '**无**'}")
    xml = f"{dst}/{name}.xml"
    LV.replace_object_visual(xml, src)  if gen == "hunyuan3d-2.1" else LV.replace_object_visual(xml, src, generator=gen)
    tex = next(t.get("file") for t in ET.parse(xml).getroot().iter("texture") if t.get("file"))
    jpg = [c for c in glob.glob(f"{src_dir}/{name}/*.jpg") if "metallic" not in c and "roughness" not in c][0]
    Image.open(jpg).save(os.path.join(dst, tex))
    dist = MAN[name]["views"][0]["camera_distance_m"]
    rows.append([shot(xml, az, dist) for az in (35, 125)])
G = Image.new("RGB", (R*2, R*len(rows)), "white")
for i, r in enumerate(rows):
    for j, im in enumerate(r): G.paste(im, (j*R, i*R))
G.save("/root/tex_smoke.png"); print("写出 /root/tex_smoke.png")
