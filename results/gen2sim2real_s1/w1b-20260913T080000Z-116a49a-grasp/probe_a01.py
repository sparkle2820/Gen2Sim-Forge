"""Why do the fingers never touch A01?

contacts=0 while the object still rose 11.5 mm is not self-consistent, so the
harness is measuring something other than what it claims.  Print the geometry
and the contact set at each phase rather than guessing.
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/assets")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/env")
import _modpath  # noqa: F401
_modpath.setup()

import mujoco  # noqa: E402
from asset_package import load_package  # noqa: E402

sys.path.insert(0, "/root")
from run_grasp_acceptance import build_scene, CLOSE, SETTLE  # noqa: E402

for asset in ("A01", "A04"):
    root = Path("/root/asset_packages") / asset
    manifest = load_package(root / "package.json", expected_asset_id=asset)
    mesh_ref = manifest["physics"]["canonical_mesh"]
    mesh = trimesh.load(Path(mesh_ref["path"]), process=False, force="mesh")
    lo, hi = mesh.bounds
    print("=== %s ===" % asset)
    print("  mesh bounds lo=%s hi=%s" % (np.round(lo, 4), np.round(hi, 4)))
    print("  extents x=%.4f y=%.4f z=%.4f" % tuple(np.round(hi - lo, 4)))

    xml, geom = build_scene(manifest, root, "coacd")
    print("  open_x=%.4f close_x=%.4f (half width %.4f)"
          % (geom["open_x"], geom["close_x"], geom["width_x"] / 2))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gid = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g): g
           for g in range(model.ngeom)}
    fingers = {gid["finger_l"], gid["finger_r"]}
    hulls = {g for n, g in gid.items() if n and n.startswith("hull")}
    fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fl")
    fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fr")
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    lfb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "finger_l")
    rfb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "finger_r")

    for _ in range(SETTLE):
        mujoco.mj_step(model, data)
    print("  after settle: obj pos=%s  ncon=%d"
          % (np.round(data.xpos[obj], 4), data.ncon))

    delta = geom["open_x"] - geom["close_x"]
    for t in range(CLOSE):
        f = (t + 1) / CLOSE
        data.ctrl[fl] = -delta * f
        data.ctrl[fr] = delta * f
        mujoco.mj_step(model, data)
    pairs = []
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        pairs.append("%s/%s" % (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, a),
                                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, b)))
    touching = sum(1 for i in range(data.ncon)
                   if (data.contact[i].geom1 in fingers and data.contact[i].geom2 in hulls)
                   or (data.contact[i].geom2 in fingers and data.contact[i].geom1 in hulls))
    print("  after close: obj=%s  L finger=%s  R finger=%s"
          % (np.round(data.xpos[obj], 4), np.round(data.xpos[lfb], 4),
             np.round(data.xpos[rfb], 4)))
    print("  finger-object contacts=%d, all contacts=%d: %s"
          % (touching, data.ncon, pairs[:6]))
    # how wide is the object where the fingers actually are?
    zf = float(data.xpos[lfb][2])
    slab = mesh.vertices[np.abs(mesh.vertices[:, 2] - (zf - 0.002)) < 0.005]
    if len(slab):
        print("  object x-extent at finger height: %.4f (fingers span %.4f)"
              % (float(slab[:, 0].max() - slab[:, 0].min()),
                 2 * abs(float(data.xpos[lfb][0]))))
    print()
