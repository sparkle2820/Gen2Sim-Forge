# 只读诊断：同一生成件，四种写 msh 的方式（合并顶点与否 × V 翻转与否），在资产副本上渲染对比。
import os, sys, shutil, glob, json
import numpy as np, trimesh
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
from PIL import Image, ImageDraw
sys.path.insert(0, "/root")
import libero_visual as LV
from render_inputs_v2 import framed_xml
from libero_swap import object_dir
import xml.etree.ElementTree as ET
MAN = json.load(open("/root/gen_inputs_v3/manifest.json")); R = 220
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
ORIG = LV.mesh_to_msh_arrays
def variant(merge, flip):
    def f(mesh):
        m = mesh.copy()
        if merge: m.merge_vertices(merge_tex=True, merge_norm=True)
        V = np.asarray(m.vertices, np.float32); N = np.asarray(m.vertex_normals, np.float32)
        uv = np.asarray(m.visual.uv, np.float32).copy()
        if flip: uv[:, 1] = 1.0 - uv[:, 1]
        return V, N, uv, np.asarray(m.faces, np.int32)
    return f
cases = [("seed3d-2.0", "/root/seed3d_d3s_painted"), ("hunyuan3d-2.1", "/root/m1_az125_painted")]
name = "red_coffee_mug"; dist = MAN[name]["views"][0]["camera_distance_m"]
rows = []
for gen, sd in cases:
    row = [Image.open(f"/root/gen_inputs_v3/{name}/{name}_az125.png").convert("RGB").resize((R, R))]
    for merge, flip in [(True, False), (False, False), (True, True), (False, True)]:
        dst = f"/root/tex_diag/{gen}_{int(merge)}{int(flip)}"; shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(object_dir(name), dst)
        LV.mesh_to_msh_arrays = variant(merge, flip)
        xml = f"{dst}/{name}.xml"
        LV.replace_object_visual(xml, f"{sd}/{name}/{name}_textured.obj", generator=gen)
        tex = next(t.get("file") for t in ET.parse(xml).getroot().iter("texture") if t.get("file"))
        jpg = [c for c in glob.glob(f"{sd}/{name}/*.jpg") if "metallic" not in c and "roughness" not in c][0]
        Image.open(jpg).save(os.path.join(dst, tex))
        im = shot(xml, 125, dist); ImageDraw.Draw(im).text((4, 4), f"{gen[:6]} merge={int(merge)} flipV={int(flip)}", fill=(0, 0, 0))
        row.append(im)
    rows.append(row)
LV.mesh_to_msh_arrays = ORIG
G = Image.new("RGB", (R*5, R*len(rows)), "white")
for i, r in enumerate(rows):
    for j, im in enumerate(r): G.paste(im, (j*R, i*R))
G.save("/root/tex_diag.png"); print("写出 /root/tex_diag.png（第 1 列是生成器输入图）")
