"""Render LIBERO's `tomato_sauce` as the generator's input image.

The point of using the benchmark's own asset rather than a photo is that it
comes with a ground truth: whatever TRELLIS.2 produces can be compared against
`textured.obj` directly, in the same frame, so "how good is the generated
asset" becomes a measurement instead of an impression. The cost is that this
measures reconstruction from a render, not generation from a real photograph,
which is the easier of the two.

MuJoCo does the rendering because it is the simulator the rest of the line
already uses and it loads the asset's own texture, so the input image is the
benchmark object rather than an untextured stand-in.

One view is rendered per requested azimuth. TRELLIS.2 takes a single image, so
the azimuth is a real choice: a box photographed face-on gives the model no
depth cue about its thickness, which is exactly the dimension a grasp cares
about. Three-quarter views are the default for that reason.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

ASSET = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
             "tomato_sauce")

SCENE = """<mujoco model="tomato_sauce_render">
  <compiler angle="radian" meshdir="{meshdir}" texturedir="{meshdir}"/>
  <visual>
    <global offwidth="{res}" offheight="{res}"/>
    <headlight ambient="0.6 0.6 0.6" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <mesh name="obj" file="textured.obj"/>
    <texture name="tex" type="2d" file="texture_map.png"/>
    <material name="mat" texture="tex" specular="0.1" shininess="0.1"/>
    <texture name="bg" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1"
             width="8" height="8"/>
  </asset>
  <worldbody>
    <light pos="{lx} {ly} {lz}" dir="{ldx} {ldy} {ldz}" directional="true"
           diffuse="0.7 0.7 0.7"/>
    <body name="obj" pos="0 0 0">
      <geom type="mesh" mesh="obj" material="mat"/>
    </body>
    <camera name="cam" pos="{cx} {cy} {cz}" xyaxes="{xx} {xy} {xz} {ux} {uy} {uz}"/>
  </worldbody>
</mujoco>
"""


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo's camera xyaxes: the camera's own x and y in world coordinates."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, float))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return right, cam_up


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--azimuths", default="35,125,215")
    ap.add_argument("--elevation", type=float, default=25.0)
    ap.add_argument("--outdir", default="/root/w5_input")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import trimesh
    from PIL import Image

    mesh = trimesh.load(ASSET / "textured.obj", process=False, force="mesh")
    lo, hi = mesh.bounds
    centre = (lo + hi) / 2.0
    radius = float(np.linalg.norm(hi - lo)) / 2.0
    dist = radius * 3.2
    print("tomato_sauce: %d verts %d faces extents %s mm watertight=%s"
          % (len(mesh.vertices), len(mesh.faces),
             [round(float(v) * 1000, 1) for v in (hi - lo)], mesh.is_watertight),
          flush=True)

    os.makedirs(args.outdir, exist_ok=True)
    rows = []
    for az in [float(a) for a in args.azimuths.split(",")]:
        el = math.radians(args.elevation)
        a = math.radians(az)
        eye = centre + dist * np.array([math.cos(el) * math.cos(a),
                                        math.cos(el) * math.sin(a),
                                        math.sin(el)])
        right, cam_up = look_at(eye, centre)
        xml = SCENE.format(
            meshdir=str(ASSET), res=args.res,
            lx=eye[0], ly=eye[1], lz=eye[2] + radius,
            ldx=centre[0] - eye[0], ldy=centre[1] - eye[1], ldz=-1.0,
            cx=eye[0], cy=eye[1], cz=eye[2],
            xx=right[0], xy=right[1], xz=right[2],
            ux=cam_up[0], uy=cam_up[1], uz=cam_up[2])
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, args.res, args.res) as r:
            r.update_scene(data, camera="cam")
            img = r.render()
        path = Path(args.outdir) / ("tomato_sauce_az%03d.png" % int(az))
        Image.fromarray(img).save(path)
        frac = float((img.reshape(-1, 3).max(axis=1) < 250).mean())
        print("az=%5.1f -> %s  object covers %.1f%% of the frame"
              % (az, path.name, frac * 100), flush=True)
        rows.append({"azimuth_deg": az, "elevation_deg": args.elevation,
                     "path": str(path), "object_fraction": frac})

    (Path(args.outdir) / "render.json").write_text(json.dumps(
        {"asset": str(ASSET / "textured.obj"),
         "extents_m": [float(v) for v in (hi - lo)],
         "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
         "watertight": bool(mesh.is_watertight),
         "resolution": args.res, "views": rows}, indent=1))
    print("wrote %s" % (Path(args.outdir) / "render.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
