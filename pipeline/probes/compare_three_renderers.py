#!/usr/bin/env python3
"""Three renderers on one pinned state: MuJoCo, MJWarp, Newton.

`docs/09` records a render gap that is only partly explained. Directional lights
account for four libero_10 tasks at MAE 40-46, but **libero_object measures 38.4
with zero directional lights**.

The corpus builder's own docstring attributes that second one to material
fallback -- MJWarp's raycaster is "lambertian diffuse only, no physically based
material properties" while MuJoCo rasterises with 4x MSAA. ⚠️ That is an
assertion, not a measurement: unlike the directional-light finding, no
single-field isolation supports it. A third renderer is one way to test it.

Newton is a useful third point precisely because of how it renders:

    MuJoCo    rasteriser
    MJWarp    raycaster
    Newton    raytracer

If Newton also disagrees with MuJoCo by ~13-38, the gap points at
raytracing-vs-rasterisation as a methodology difference. If Newton agrees with
MuJoCo, it points at MJWarp specifically. Either answer narrows a question that
has been open since the cross-suite measurement.

## Depth is compared first, and RGB is refused if depth disagrees

The camera pose has to be transported from MuJoCo's convention into Newton's,
and a wrong pose produces a large MAE that says nothing about renderers. Depth
depends only on geometry and camera placement -- no lighting, no materials -- so
it isolates exactly the part that could be my transport error.

**If depth does not match, the RGB numbers are not reported.** A shading
comparison built on a mis-aimed camera is worse than no comparison, because the
number looks like an answer.

⚠️ This script needs the Newton annotation patch (upstream issue #3941) and a
mesh conversion pass, both applied here rather than assumed.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
# Depth agreement required before any RGB number is reported. MuJoCo's depth
# buffer and a raytracer's ray distance are not the same quantity to the last
# bit, so this is a "same geometry, same pose" threshold, not an equality test.
DEPTH_AGREEMENT_M = 0.02


def patch_newton_annotations() -> None:
    """Work around upstream issue #3941 (newton-physics/newton).

    `solvers/solver.py` annotates `wp.array[wp.bool] | None` without postponed
    evaluation, which Python 3.10's `typing._type_check` rejects, so
    `ModelBuilder()` raises before any user code runs. Recompiling that one
    module with PEP 563 enabled is the same fix as the upstream one-liner.

    ⚠️ Raises if the module cannot be patched. A silent skip would leave the
    caller with a `TypeError` several frames away from the cause.
    """
    import __future__ as _future
    import importlib.util

    import newton

    name = "newton._src.solvers.solver"
    if name in sys.modules:
        return
    path = os.path.join(os.path.dirname(newton.__file__), "_src", "solvers", "solver.py")
    if not os.path.isfile(path):
        raise RuntimeError(
            f"cannot patch newton: {path} not found. Upstream may have moved it; "
            f"check whether issue #3941 is fixed and drop this patch if so.")
    src = open(path).read()
    if "from __future__ import annotations" in src.split("\n\n")[0]:
        return                      # upstream fixed it; nothing to do
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(src, path, "exec", flags=_future.annotations.compiler_flag),
         module.__dict__)
    sys.modules[name] = module


def mjcf_with_converted_meshes(mjm, out_dir: str) -> str:
    """Write an MJCF whose meshes Newton's importer can read.

    Newton routes meshes through trimesh, which cannot read MuJoCo's `.msh`
    (`NotImplementedError: file_type 'msh' not supported`). LIBERO ships 88 of
    them. Rather than parse that format, the meshes are dumped from the already
    compiled model -- which is also more faithful, since it is the geometry
    MuJoCo actually simulates.

    ⚠️ Meshes are matched by the `name=` attribute, not the filename. They are
    not always the same, and matching on the filename silently left 14 `.msh`
    references in place on the first attempt.
    """
    import mujoco

    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    xml_path = os.path.join(out_dir, "model.xml")
    mujoco.mj_saveLastXML(xml_path, mjm)

    for i in range(mjm.nmesh):
        name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_MESH, i) or f"mesh{i}"
        v0, nv = mjm.mesh_vertadr[i], mjm.mesh_vertnum[i]
        f0, nf = mjm.mesh_faceadr[i], mjm.mesh_facenum[i]
        verts = mjm.mesh_vert[v0:v0 + nv].reshape(-1, 3)
        faces = mjm.mesh_face[f0:f0 + nf].reshape(-1, 3)
        with open(os.path.join(out_dir, "meshes", name + ".obj"), "w") as fh:
            for x, y, z in verts:
                fh.write(f"v {x} {y} {z}\n")
            for a, b, c in faces:
                fh.write(f"f {a + 1} {b + 1} {c + 1}\n")

    def rewrite(match):
        tag = match.group(0)
        named = re.search(r'name="([^"]+)"', tag)
        if not named:
            return tag
        obj = os.path.join(out_dir, "meshes", named.group(1) + ".obj")
        return (re.sub(r'file="[^"]*"', f'file="{obj}"', tag)
                if os.path.exists(obj) else tag)

    # Read fully before opening for write: `open(p,"w").write(... open(p).read())`
    # truncates the file before the read runs, and the failure surfaces as a
    # parse error inside the importer.
    source = open(xml_path).read()
    rewritten = re.sub(r"<mesh\b[^>]*/>", rewrite, source)
    leftover = re.findall(r'file="[^"]*\.msh"', rewritten)
    if leftover:
        raise RuntimeError(
            f"{len(leftover)} .msh references survived rewriting, e.g. "
            f"{leftover[0]} -- Newton's importer will fail on them")
    open(xml_path, "w").write(rewritten)
    return xml_path


def mujoco_camera_world_pose(mjm, mjd, cam_name: str):
    """(position, 3x3 rotation) of a camera in world coordinates.

    Read from `cam_xpos`/`cam_xmat` after forward kinematics, not from
    `cam_pos`/`cam_quat` -- those are relative to the parent body, and a camera
    mounted on a moving link would be placed at the wrong spot.
    """
    import mujoco

    cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise KeyError(f"no camera named {cam_name!r}")
    return (np.array(mjd.cam_xpos[cid], dtype=np.float64),
            np.array(mjd.cam_xmat[cid], dtype=np.float64).reshape(3, 3),
            float(mjm.cam_fovy[cid]))


def depth_agrees(a: np.ndarray, b: np.ndarray, tol: float = DEPTH_AGREEMENT_M) -> dict:
    """Whether two depth images describe the same geometry from the same pose.

    Compared on pixels where BOTH have a hit: a raytracer marks misses with a
    negative distance while a rasteriser clamps to the far plane, and mixing
    those would report a disagreement that is only a convention difference.
    """
    hit = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    if hit.sum() < 0.1 * a.size:
        return {"ok": False, "reason": f"only {hit.sum()} co-hit pixels of {a.size}",
                "median_abs": float("nan"), "hit_fraction": float(hit.mean())}
    diff = np.abs(a[hit] - b[hit])
    med = float(np.median(diff))
    return {"ok": med <= tol, "median_abs": med, "p95_abs": float(np.percentile(diff, 95)),
            "hit_fraction": float(hit.mean()),
            "reason": "" if med <= tol else f"median depth差 {med:.4f} m > {tol} m"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--init_index", type=int, default=0)
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--work_dir", default="/tmp/three_renderers")
    a = ap.parse_args()

    patch_newton_annotations()
    import mujoco
    import newton
    import warp as wp
    from newton.sensors import SensorTiledCamera

    from cpu_oracle import render_oracle
    from warp_vec_env import libero_model_and_inits

    mjm, inits, task, _ = libero_model_and_inits(a.suite, a.task_id)
    cpu_env = render_oracle(task, resolution=a.resolution, depth=True)
    obs = cpu_env.set_init_state(np.asarray(inits[a.init_index]))
    mjd = cpu_env.sim.data
    qpos = np.array(mjd.qpos, dtype=np.float64)
    pos, rot, fovy = mujoco_camera_world_pose(mjm, mjd, a.camera)
    print(f"{a.suite} t{a.task_id} s{a.init_index}  camera={a.camera} "
          f"fovy={fovy:.1f}  pos={np.round(pos, 3)}")

    os.makedirs(a.work_dir, exist_ok=True)
    xml = mjcf_with_converted_meshes(mjm, a.work_dir)
    builder = newton.ModelBuilder()
    builder.add_mjcf(xml)
    model = builder.finalize()
    print(f"newton model: body={model.body_count} shape={model.shape_count}")

    cam = SensorTiledCamera(model)
    utils = cam.utils
    rays = utils.compute_camera_rays_pinhole(
        a.resolution, a.resolution, camera_fovs=float(np.deg2rad(fovy)))
    depth_out = utils.create_depth_image_output(a.resolution, a.resolution, camera_count=1)
    color_out = utils.create_color_image_output(a.resolution, a.resolution, camera_count=1)
    utils.create_default_light()

    # MuJoCo cameras look down -Z with +Y up. Newton's transform is
    # camera-to-world; whether its optical axis matches is exactly what the
    # depth check below decides, so no assumption is baked in here beyond the
    # raw pose.
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.reshape(9))
    xform = wp.transformf(wp.vec3f(*pos), wp.quatf(quat[1], quat[2], quat[3], quat[0]))
    transforms = wp.array([[xform]], dtype=wp.transformf)

    state = model.state()
    cam.update(state, camera_transforms=transforms, camera_rays=rays,
               color_image=color_out, depth_image=depth_out)
    newton_depth = depth_out.numpy()[0, 0]
    newton_rgba = utils.to_rgba_from_color(color_out).numpy()[0, 0]

    # No default. An absent depth image defaulted to zeros makes every pixel a
    # miss, which reads as "the poses disagree" -- the gate below then refuses
    # for a reason that has nothing to do with the poses. That happened on the
    # first run of this script.
    depth_key = f"{a.camera}_depth"
    if depth_key not in obs:
        raise RuntimeError(
            f"{depth_key} missing from the CPU observation (have "
            f"{sorted(k for k in obs if 'depth' in k) or 'no depth keys'}). "
            f"The render oracle needs depth=True.")
    mj_depth = np.asarray(obs[depth_key], dtype=np.float64).squeeze()
    verdict = depth_agrees(mj_depth, newton_depth)
    print(f"\nDEPTH  median|diff| = {verdict['median_abs']:.4f} m  "
          f"co-hit {verdict['hit_fraction']:.1%}  -> "
          f"{'AGREES' if verdict['ok'] else 'DISAGREES'}")
    if not verdict["ok"]:
        print(f"\nREFUSED: {verdict['reason']}\n"
              f"The camera pose or geometry does not transport correctly into "
              f"Newton yet. An RGB comparison built on that would produce a "
              f"number that looks like an answer.", file=sys.stderr)
        return 2

    print("depth agrees; RGB comparison is meaningful")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
