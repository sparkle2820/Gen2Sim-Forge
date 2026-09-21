# -*- coding: utf-8 -*-
"""生成器输入图 v2：直接渲染对象自己的 MJCF，不再猜 obj 文件。

v1 用「目录下第一个非 _col 的 obj」去猜视觉网格，三件猜错：
  wine_bottle 只有 32 面（选到了瓶塞）、moka_pot 1437 面（漏了把手）、
  black_book 占比 0.2%（几何不对）。
坏的输入图会污染整个 M1 批次，所以改为渲染 MJCF 本身——
它的 group=1 几何、各自的 scale 与材质都是现成且正确的，
与 libero_collision.visual_mesh_of / render_acceptance2 取同一份真相。

白色天空盒：w5e 轮已确认抠图阈值须按白底（max(RGB)<250）判，
生成器输入图也必须是白底，否则与那条口径不一致。
"""
import argparse, glob, json, math, os, sys
import numpy as np
import xml.etree.ElementTree as ET

sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir


def framed_xml(xml_path, res):
    """把对象 MJCF 读进来，加白色天空盒与全局分辨率，返回 (xml 字符串, 视觉包围盒)。"""
    tree = ET.parse(xml_path); root = tree.getroot()
    d = os.path.dirname(os.path.abspath(xml_path))
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler"); root.insert(0, comp)
    comp.set("meshdir", d); comp.set("texturedir", d)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", {"offwidth": str(res), "offheight": str(res)})
    ET.SubElement(vis, "headlight", {"ambient": "0.6 0.6 0.6",
                                     "diffuse": "0.5 0.5 0.5",
                                     "specular": "0.1 0.1 0.1"})
    asset = root.find("asset")
    ET.SubElement(asset, "texture", {"name": "__bg", "type": "skybox",
                                     "builtin": "flat", "rgb1": "1 1 1",
                                     "rgb2": "1 1 1", "width": "8", "height": "8"})
    wb = root.find("worldbody")
    ET.SubElement(wb, "camera", {"name": "cam", "pos": "0 0 1",
                                 "xyaxes": "1 0 0 0 1 0"})
    return ET.tostring(root, encoding="unicode")


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, float)); right /= np.linalg.norm(right)
    return right, np.cross(right, fwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--azimuths", default="35,125,215")
    ap.add_argument("--elevation", type=float, default=25.0)
    ap.add_argument("--outdir", default="/root/gen_inputs_v2")
    ap.add_argument("--objects", default="all")
    ap.add_argument("--target-frac", type=float, default=0.18,
                    dest="target_frac",
                    help="目标像素占比；自动收敛取景的目标值")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import mujoco
    from PIL import Image

    names = CATS if a.objects == "all" else a.objects.split(",")
    os.makedirs(a.outdir, exist_ok=True)
    manifest = {}
    print(f"{'对象':22s} {'视觉geom':>8s} {'尺寸 mm':>24s} {'占比 %':>16s}")
    for name in names:
        xml = os.path.join(object_dir(name), name + ".xml")
        if not os.path.exists(xml):
            print(f"{name:22s} 无主 XML，跳过"); continue
        try:
            model = mujoco.MjModel.from_xml_string(framed_xml(xml, a.res))
        except Exception as e:
            print(f"{name:22s} 编译失败 {str(e)[:60]}"); continue
        data = mujoco.MjData(model); mujoco.mj_forward(model, data)

        # 视觉几何的包围盒（米制，已含各自 scale）
        lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
        nvis = 0
        for g in range(model.ngeom):
            if model.geom_group[g] != 1:
                continue
            nvis += 1
            r = float(model.geom_rbound[g])
            p = np.array(data.geom_xpos[g])
            lo = np.minimum(lo, p - r); hi = np.maximum(hi, p + r)
        if nvis == 0:
            print(f"{name:22s} 无 group=1 几何，跳过"); continue
        centre = (lo + hi) / 2.0
        radius = float(np.linalg.norm(hi - lo)) / 2.0
        dist = radius * 2.6      # 起点；下面按实测占比自动收敛

        opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        od = os.path.join(a.outdir, name); os.makedirs(od, exist_ok=True)
        rows, fracs = [], []
        with mujoco.Renderer(model, a.res, a.res) as rr:
            # 先用第一个方位角把距离收敛好，三个视角共用同一距离（尺度可比）
            dist_i = dist
            az0 = float(a.azimuths.split(",")[0])
            for _ in range(3):
                cam.lookat[:] = centre; cam.distance = dist_i
                cam.azimuth = az0; cam.elevation = -a.elevation
                rr.update_scene(data, camera=cam, scene_option=opt)
                im = rr.render()
                f = float((im.reshape(-1, 3).max(axis=1) < 250).mean())
                if f <= 0:
                    dist_i *= 0.6; continue
                if abs(f - a.target_frac) / a.target_frac < 0.15:
                    break
                # 占比 ~ 1/距离^2，所以距离按 sqrt 比例调
                dist_i *= float(np.sqrt(f / a.target_frac))
                dist_i = max(dist_i, radius * 1.05)   # 不进物体内部
            for az in [float(x) for x in a.azimuths.split(",")]:
                cam.lookat[:] = centre; cam.distance = dist_i
                cam.azimuth = az; cam.elevation = -a.elevation
                rr.update_scene(data, camera=cam, scene_option=opt)
                img = rr.render()
                p_ = os.path.join(od, f"{name}_az{int(az):03d}.png")
                Image.fromarray(img).save(p_)
                frac = float((img.reshape(-1, 3).max(axis=1) < 250).mean())
                fracs.append(frac)
                rows.append({"azimuth_deg": az, "elevation_deg": a.elevation,
                             "path": p_, "object_fraction": frac,
                             "camera_distance_m": dist_i})
        ext_mm = [round(float(v) * 1000, 1) for v in (hi - lo)]
        print(f"{name:22s} {nvis:8d} {str(ext_mm):>24s} "
              f"{min(fracs)*100:6.1f}-{max(fracs)*100:5.1f}")
        manifest[name] = {"visual_geoms": nvis, "extents_mm": ext_mm, "views": rows}
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"),
              indent=1, ensure_ascii=False)
    lowest = sorted(manifest.items(),
                    key=lambda kv: min(v["object_fraction"] for v in kv[1]["views"]))[:3]
    print(f"\n{len(manifest)}/{len(names)} 件产出")
    print("占比最低三件（生成器最可能出问题的）:",
          ", ".join(f"{k} {min(v['object_fraction'] for v in d['views'])*100:.1f}%"
                    for k, d in lowest))


if __name__ == "__main__":
    main()
