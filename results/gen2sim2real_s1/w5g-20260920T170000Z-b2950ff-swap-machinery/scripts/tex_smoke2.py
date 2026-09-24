# 只读冒烟（资产副本）：修后的贴图写法，两家 × 6 件，az125 渲染，与生成器输入图并排。
import os, sys, shutil, glob, json
import numpy as np
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
import libero_visual as LV
from render_inputs_v2 import framed_xml
from libero_swap import object_dir
import xml.etree.ElementTree as ET
MAN = json.load(open("/root/gen_inputs_v3/manifest.json")); R = 180
SUB = json.load(open("/root/dose_subsets.json"))["D2a"]
VIEW = {"red_coffee_mug": "125", "white_yellow_mug": "125"}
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
G = Image.new("RGB", (R*3, R*len(SUB)), "white")
for i, name in enumerate(SUB):
    v = VIEW.get(name, "035"); dist = MAN[name]["views"][0]["camera_distance_m"]
    G.paste(Image.open(f"/root/gen_inputs_v3/{name}/{name}_az{v}.png").convert("RGB").resize((R, R)), (0, i*R))
    hy = "/root/m1_az125_painted" if name in VIEW else "/root/m1_painted"
    for j, (gen, sd) in enumerate([("hunyuan3d-2.1", hy), ("seed3d-2.0", "/root/seed3d_d3s_painted")]):
        dst = f"/root/tex_smoke2/{gen}_{name}"; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(object_dir(name), dst)
        xml = f"{dst}/{name}.xml"
        info = LV.replace_object_visual(xml, f"{sd}/{name}/{name}_textured.obj", generator=gen)
        tex = next(t.get("file") for t in ET.parse(xml).getroot().iter("texture") if t.get("file"))
        jpg = [c for c in glob.glob(f"{sd}/{name}/*.jpg") if "metallic" not in c and "roughness" not in c][0]
        Image.open(jpg).save(os.path.join(dst, tex))
        im = shot(xml, int(v), dist); ImageDraw.Draw(im).text((3, 3), f"{gen[:7]} {info['faces']}f", fill=(0, 0, 0))
        G.paste(im, ((j+1)*R, i*R))
    print(name, "ok", flush=True)
G.save("/root/tex_smoke2.png"); print("写出 /root/tex_smoke2.png（列：输入图 | Hunyuan3D | Seed3D）")
