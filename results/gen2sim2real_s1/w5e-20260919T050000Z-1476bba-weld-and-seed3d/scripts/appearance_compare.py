"""Appearance face: does the generated asset LOOK like the LIBERO object?

Geometry was measured in w5c/w5e.  This measures the other face: each generator's
textured mesh is aligned onto the benchmark, both are rendered from the same camera
poses with their own textures, and the generated render is compared against the
benchmark render pixel for pixel.

Scope, stated rather than discovered later:
  * Hunyuan3D is absent.  Its shape stack carries no texture at all (`ColorVisuals`, no
    UV); the paint stack was never downloaded.  That absence is the finding for the
    current deployment, not an oversight in this script.
  * The alignment is the same ICP `mesh_other` call the registration used, but this time
    the whole transform is kept, not only the recovered scale -- rendering at shared
    poses needs the rotation and translation too.
  * The comparison is against the BENCHMARK's render, not against a photograph.  It
    answers "does this stand in for the LIBERO asset", which is what the pipeline needs;
    it does not answer "is this what a real tomato sauce can looks like".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, "/root/a07_testrepo/pipeline/assets")
from mesh_weld import weld  # noqa: E402

GT = ("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
      "tomato_sauce/textured.obj")
ARMS = [
    ("trellis2", "/root/w5_gen/tomato_sauce_seed%d.glb"),
    ("seed3d", "/root/seed3d_gen/tomato_sauce_seed%d.glb"),
]
SEEDS = (42, 43, 44)
GT_SCALE = 0.01
OUT = "/root/appearance_cmp"

SCENE = """<mujoco model="appearance">
  <compiler angle="radian" meshdir="{d}" texturedir="{d}"/>
  <visual>
    <global offwidth="{r}" offheight="{r}"/>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <mesh name="obj" file="{mesh}"/>
    <texture name="tex" type="2d" file="{tex}"/>
    <material name="mat" texture="tex" specular="0.1" shininess="0.1"/>
    <texture name="bg" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0"
             width="8" height="8"/>
  </asset>
  <worldbody>
    <light pos="{lx} {ly} {lz}" dir="{ldx} {ldy} {ldz}" directional="true"
           diffuse="0.75 0.75 0.75"/>
    <geom type="mesh" mesh="obj" material="mat"/>
    <camera name="cam" pos="{cx} {cy} {cz}" xyaxes="{xx} {xy} {xz} {ux} {uy} {uz}"/>
  </worldbody>
</mujoco>
"""


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    return max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces)).copy()


def export_textured(m, out_dir, stem):
    """OBJ + MTL + a single base-colour PNG, which is all the MuJoCo scene above reads."""
    os.makedirs(out_dir, exist_ok=True)
    img = None
    v = m.visual
    mat = getattr(v, "material", None)
    for attr in ("baseColorTexture", "image"):
        img = getattr(mat, attr, None) if mat is not None else None
        if img is not None:
            break
    if img is None or getattr(v, "uv", None) is None:
        return None, None
    tex = os.path.join(out_dir, stem + "_tex.png")
    img.convert("RGB").save(tex)
    obj = os.path.join(out_dir, stem + ".obj")
    # write UVs by hand: trimesh's OBJ exporter drops the material link we need
    with open(obj, "w") as f:
        f.write("mtllib %s.mtl\nusemtl m\n" % stem)
        for p in np.asarray(m.vertices):
            f.write("v %.6f %.6f %.6f\n" % tuple(p))
        uv = np.asarray(v.uv)
        for t in uv:
            f.write("vt %.6f %.6f\n" % (t[0], t[1]))
        for face in np.asarray(m.faces):
            f.write("f %d/%d %d/%d %d/%d\n" % (face[0] + 1, face[0] + 1, face[1] + 1,
                                               face[1] + 1, face[2] + 1, face[2] + 1))
    with open(os.path.join(out_dir, stem + ".mtl"), "w") as f:
        f.write("newmtl m\nmap_Kd %s\n" % os.path.basename(tex))
    return obj, os.path.basename(tex)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, float))
    right /= np.linalg.norm(right)
    return right, np.cross(right, fwd)


def render(obj, tex, azimuths, res, centre, radius, elevation=25.0):
    import mujoco
    frames = []
    for az in azimuths:
        el, a = math.radians(elevation), math.radians(az)
        eye = centre + radius * 3.0 * np.array([math.cos(el) * math.cos(a),
                                                math.cos(el) * math.sin(a), math.sin(el)])
        right, up = look_at(eye, centre)
        xml = SCENE.format(d=os.path.dirname(obj), mesh=os.path.basename(obj), tex=tex,
                           r=res, lx=eye[0], ly=eye[1], lz=eye[2] + radius,
                           ldx=centre[0] - eye[0], ldy=centre[1] - eye[1], ldz=-1.0,
                           cx=eye[0], cy=eye[1], cz=eye[2],
                           xx=right[0], xy=right[1], xz=right[2],
                           ux=up[0], uy=up[1], uz=up[2])
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, res, res) as r:
            r.update_scene(data, camera="cam")
            frames.append(r.render())
    return frames


def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if m == 0 else 10 * math.log10(255.0 ** 2 / m)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--views", type=int, default=8)
    args = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    os.makedirs(OUT, exist_ok=True)
    gt = weld(biggest(GT))
    gt.apply_scale(GT_SCALE)
    centre = (gt.bounds[0] + gt.bounds[1]) / 2.0
    radius = float(np.linalg.norm(gt.bounds[1] - gt.bounds[0])) / 2.0
    az = [360.0 * i / args.views for i in range(args.views)]

    gt_obj, gt_tex = export_textured(gt, OUT, "benchmark")
    if gt_obj is None:
        print("benchmark has no texture; nothing to compare against")
        return 1
    gt_frames = render(gt_obj, gt_tex, az, args.res, centre, radius)
    print("benchmark rendered at %d views" % len(gt_frames), flush=True)

    rows, sheet = [], [np.concatenate([_lab(f, "benchmark" if i == 0 else "")
                                       for i, f in enumerate(gt_frames)], axis=1)]
    for fam, pattern in ARMS:
        for seed in SEEDS:
            p = pattern % seed
            if not os.path.exists(p):
                continue
            m = weld(biggest(p))
            matrix, cost = trimesh.registration.mesh_other(m, gt, samples=2000, scale=True,
                                                          icp_first=10, icp_final=50)
            m.apply_transform(matrix)
            stem = "%s_%d" % (fam, seed)
            obj, tex = export_textured(m, OUT, stem)
            if obj is None:
                print("%-12s no texture, skipped" % stem, flush=True)
                continue
            frames = render(obj, tex, az, args.res, centre, radius)
            vals = [psnr(f, g) for f, g in zip(frames, gt_frames)]
            rows.append({"arm": stem, "icp_cost": float(cost),
                         "psnr_per_view": vals, "psnr_mean": float(np.mean(vals))})
            sheet.append(np.concatenate(
                [_lab(f, stem if i == 0 else "") for i, f in enumerate(frames)], axis=1))
            print("%-12s icp %.2e  PSNR vs benchmark render: mean %5.2f dB  per view %s"
                  % (stem, cost, np.mean(vals), [round(v, 1) for v in vals]), flush=True)

    Image.fromarray(np.concatenate(sheet, axis=0)).save(
        os.path.join(OUT, "appearance_sheet.png"))
    json.dump({"views": az, "res": args.res, "rows": rows},
              open(os.path.join(OUT, "appearance.json"), "w"), indent=1)
    for fam, _ in ARMS:
        v = [r["psnr_mean"] for r in rows if r["arm"].startswith(fam)]
        if v:
            print("%-10s mean %5.2f dB over %d seeds (spread %.2f)"
                  % (fam, float(np.mean(v)), len(v), max(v) - min(v)))
    print("wrote %s/appearance_sheet.png" % OUT)
    return 0


def _lab(img, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    if text:
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 10 + 7 * len(text), 17], fill=(0, 0, 0))
        d.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(im)


if __name__ == "__main__":
    raise SystemExit(main())
