"""Acceptance material for the generator comparison: contact sheet + turntable videos.

Renders the meshes that actually come out of S2 -- the canonical mesh each arm would
ship -- not the raw generator output, so what is on screen is what would go into a
package.  MuJoCo EGL does the rendering because that is the renderer the rest of the
line uses; the mesh is drawn untextured on a neutral background so geometry, not
texture, is what the eye compares.

Two artefacts:
  sheet_<object>.png      rows = arm, columns = four azimuths, plus the benchmark row
                          first so every generated row can be read against it
  turntable_<arm>.mp4     36 frames, 10 degrees apart, for the arms worth watching move
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

SCENE = """<mujoco model="check">
  <compiler angle="radian" meshdir="{meshdir}"/>
  <visual>
    <global offwidth="{w}" offheight="{h}"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>
    <mesh name="obj" file="{mesh}"/>
    <texture name="bg" type="skybox" builtin="flat" rgb1="0.13 0.14 0.16"
             rgb2="0.13 0.14 0.16" width="8" height="8"/>
    <material name="mat" rgba="0.80 0.80 0.83 1" specular="0.2" shininess="0.25"/>
  </asset>
  <worldbody>
    <light pos="{lx} {ly} {lz}" dir="{ldx} {ldy} {ldz}" directional="true"
           diffuse="0.8 0.8 0.8"/>
    <geom type="mesh" mesh="obj" material="mat"/>
    <camera name="cam" pos="{cx} {cy} {cz}" xyaxes="{xx} {xy} {xz} {ux} {uy} {uz}"/>
  </worldbody>
</mujoco>
"""


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, float))
    right /= np.linalg.norm(right)
    return right, np.cross(right, fwd)


def render(mesh_path, azimuths, res, elevation=22.0):
    import mujoco
    import trimesh

    m = trimesh.load(mesh_path, process=False, force="mesh")
    lo, hi = m.bounds
    centre = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo)) / 2.0
    dist = radius * 2.9
    frames = []
    for az in azimuths:
        el, a = np.radians(elevation), np.radians(az)
        eye = centre + dist * np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a),
                                        np.sin(el)])
        right, up = look_at(eye, centre)
        xml = SCENE.format(meshdir=os.path.dirname(mesh_path),
                           mesh=os.path.basename(mesh_path), w=res, h=res,
                           lx=eye[0], ly=eye[1], lz=eye[2] + radius,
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


def label(img, text, sub=""):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 10 + 7 * max(len(text), len(sub)), 30 if sub else 17],
                fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    if sub:
        d.text((4, 15), sub, fill=(180, 210, 255))
    return np.asarray(im)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/s2_cond_weld")
    ap.add_argument("--object", default="tomato_sauce")
    ap.add_argument("--out", default="/root/check_w5d")
    ap.add_argument("--res", type=int, default=420)
    ap.add_argument("--turntable", default="benchmark,t2_43,hy_43")
    args = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image

    os.makedirs(args.out, exist_ok=True)
    ledger = json.load(open(os.path.join(args.root, "s2_conditional.json")))
    by = {r["tag"]: r for r in ledger}
    order = [t for t in ("benchmark", "t2_42", "t2_43", "t2_44",
                         "hy_42", "hy_43", "hy_44", "sd_42", "sd_43", "sd_44")
             if t in by and "s2_failed" not in by[t]]
    AZ = [35, 125, 215, 305]

    rows = []
    for tag in order:
        rec = by[tag]
        path = os.path.join(args.root, tag, "canonical.obj")
        if not os.path.exists(path):
            print("skip %s: no canonical.obj" % tag, flush=True)
            continue
        f = rec["final"]
        sub = ("%.1f cm3  %d hull%s  euler %d  %s" %
               (f["volume_cm3"], rec["coacd"]["hulls"],
                "" if rec["coacd"]["hulls"] == 1 else "s", f["euler"],
                "repaired" if rec["repair"]["applied"] else "no repair"))
        frames = render(path, AZ, args.res)
        rows.append(np.concatenate(
            [label(frames[0], tag, sub)] + [label(x, "") for x in frames[1:]], axis=1))
        print("rendered %-10s %s" % (tag, sub), flush=True)

    sheet = os.path.join(args.out, "sheet_%s.png" % args.object)
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet)
    print("wrote %s" % sheet, flush=True)

    import imageio.v2 as imageio
    for tag in [t.strip() for t in args.turntable.split(",") if t.strip() in by]:
        path = os.path.join(args.root, tag, "canonical.obj")
        if not os.path.exists(path):
            continue
        frames = render(path, list(range(0, 360, 10)), args.res)
        mp4 = os.path.join(args.out, "turntable_%s_%s.mp4" % (args.object, tag))
        imageio.mimsave(mp4, frames, fps=12, quality=8)
        print("wrote %s" % mp4, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
