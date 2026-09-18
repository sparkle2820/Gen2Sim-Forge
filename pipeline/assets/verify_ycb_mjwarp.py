#!/usr/bin/env python3
"""Gate 8 (render) + proof that an ingested asset simulates in parallel on MJWarp.

Two things happen here and they are deliberately in one file, because the render
gate's threshold is a measurement taken in this run rather than a constant:

  1. N worlds of the asset are stepped on MJWarp and checked for finiteness.
     `CONTEXT.md`'s 规模通道 is the only channel whose numbers say anything about
     scale, and "it loads" is not "it steps".
  2. The same state is rendered by CPU MuJoCo and by MJWarp's ray tracer, and
     the MAE between them is compared against the MAE that LIBERO's OWN assets
     produce IN THIS SAME RIG.

⚠ Why the baseline is re-measured instead of using `render_mae_threshold=20`:
`docs/09` measures per-task MAE spanning 17x inside a single suite and bimodal
across it, so a fixed constant is a different criterion for every asset --
exactly the 换分母 mistake `docs/12` records. And `contracts.py` already notes
that the constant 20 meant different things before and after the MAE definition
moved. A floor measured beside the effect, in the same run, is the only version
of this comparison that survives its own history.

⚠ Orientation: the two renderers do not agree on image handedness by default
(`contracts.py`: MJWarp's raycaster emits right-side-up, robosuite's
`agentview_image` arrives upside down). This script reports the MAE under BOTH
the identity and the vertical flip and gates on the identity, because silently
taking the smaller of the two is how an orientation bug becomes a small number.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

_RENDER_CALLS = {"stock": 0, "gl_clamp": 0}


def requested_gl_clamp_order(raw=None):
    """Resolve the renderer arm without accepting misspelled truthy values."""
    value = os.environ.get("MJWARP_GL_CLAMP_ORDER", "0") if raw is None else str(raw)
    normalized = value.strip().lower()
    if normalized in ("", "0", "false"):
        return False
    if normalized in ("1", "true"):
        return True
    raise ValueError(
        "MJWARP_GL_CLAMP_ORDER must be one of 0/1/false/true, "
        f"got {value!r}"
    )


def _sha256_path(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_renderer(gl_clamp_order):
    """Build the selected implementation and return auditable provenance."""
    import mujoco_warp as mjw

    if gl_clamp_order:
        import mjwarp_gl_clamp
        mjwarp_gl_clamp.build()
        # Warp decorators make inspect.getsourcefile(module.render) point at
        # warp_util.py.  Record the exact on-disk source that Adjoint actually
        # re-reads instead; this is the artifact whose patched anchors matter.
        source_path = mjwarp_gl_clamp.generated_source_path()
        implementation = "mjwarp_gl_clamp.render"
    else:
        import mjwarp_gl_clamp
        source_path = mjwarp_gl_clamp.upstream_source_path()
        implementation = "mujoco_warp.render"
    if not source_path or not os.path.isfile(source_path):
        raise RuntimeError(
            f"cannot prove renderer source for {implementation}: {source_path!r}"
        )
    return {
        "implementation": implementation,
        "source_path": os.path.abspath(source_path),
        "source_sha256": _sha256_path(source_path),
    }


def dispatch_render(mjw, model, data, render_context, gl_clamp_order):
    """Call the selected renderer; the environment variable alone is not proof."""
    key = "gl_clamp" if gl_clamp_order else "stock"
    if gl_clamp_order:
        import mjwarp_gl_clamp
        result = mjwarp_gl_clamp.render(model, data, render_context)
    else:
        result = mjw.render(model, data, render_context)
    _RENDER_CALLS[key] += 1
    if _RENDER_CALLS[key] == 1:
        print(
            f"[verify-render] gl_clamp_order={int(gl_clamp_order)} "
            f"implementation={'mjwarp_gl_clamp.render' if gl_clamp_order else 'mujoco_warp.render'} "
            "runtime_call=1",
            flush=True,
        )
    return result


def simulation_verdict(row):
    """Adjudicate the parallel simulation independently from render quality."""
    passed = bool(row.get("finite", False))
    measured = {
        "finite": passed,
        "nworld": row.get("nworld"),
        "steps": row.get("steps"),
        "qpos_absmax": row.get("qpos_absmax"),
        "qvel_absmax": row.get("qvel_absmax"),
    }
    if passed:
        detail = (
            f"{measured['nworld']} worlds remained finite for "
            f"{measured['steps']} steps"
        )
    else:
        detail = (
            "non-finite qpos/qvel after parallel simulation; a render verdict "
            "cannot override a dynamics failure"
        )
    return {"passed": passed, "detail": detail, "measured": measured}


def cpu_render(model, data, width=128, height=128, cam="probe"):
    import mujoco
    with mujoco.Renderer(model, height=height, width=width) as r:
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        # visual geoms only -- LIBERO/robosuite put collision in group 0 and the
        # textured visual geoms in group 1, and MJWarp is asked for the same set
        opt.geomgroup[:] = 0
        opt.geomgroup[1] = 1
        r.update_scene(data, camera=cam, scene_option=opt)
        return r.render()


def mjwarp_step_and_render(model, data, nworld, steps, width=128, height=128,
                           cam="probe", gl_clamp_order=None):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    m = mjw.put_model(model)
    d = mjw.put_data(model, data, nworld=nworld, nconmax=nworld * 512,
                     njmax=nworld * 512)
    for _ in range(steps):
        mjw.step(m, d)
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    finite = bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    active = [False] * model.ncam
    active[cam_id] = True
    rc = mjw.create_render_context(model, nworld=nworld, cam_res=(width, height),
                                   render_rgb=True, render_depth=False,
                                   use_shadows=False, enabled_geom_groups=[1],
                                   cam_active=active)
    rgb = wp.zeros((nworld, height, width), dtype=wp.vec3, device=d.qpos.device)
    mjw.refit_bvh(m, d, rc)
    if gl_clamp_order is None:
        gl_clamp_order = requested_gl_clamp_order()
    dispatch_render(mjw, m, d, rc, bool(gl_clamp_order))
    mjw.get_rgb(rc, 0, rgb)
    img = (np.clip(rgb.numpy(), 0.0, 1.0) * 255).astype(np.uint8)
    return {"finite": finite, "nworld": nworld, "steps": steps,
            "qpos_absmax": float(np.abs(qpos).max()),
            "qvel_absmax": float(np.abs(qvel).max())}, img[0]


def fit_probe_camera(model, data, body_name, k):
    """Move the `probe` camera so its distance scales with the object.

    This is DEVICE, not criterion: `check_render`'s thresholds are untouched and
    K=0 returns an empty dict without touching a single byte of `model.cam_pos`,
    so the previous behaviour is exactly reproducible.

    The AABB is taken over the geoms of `body_name` and its descendants, from
    `geom_xpos ± geom_rbound` on the initial state, with the `_floor` plane
    excluded -- including it would make every object look the size of the room.
    Only the distance along the original direction changes; `cam_quat` and any
    `xyaxes` are left alone, so the camera keeps looking where it looked.
    """
    import mujoco
    if not k:
        return {}
    info = {"camera_fit": float(k)}
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        info["camera_fit_skipped"] = f"no body named {body_name!r}"
        return info

    def in_subtree(b):
        while b > 0:
            if b == bid:
                return True
            b = int(model.body_parentid[b])
        return False

    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    n_used = 0
    for gid in range(model.ngeom):
        if not in_subtree(int(model.geom_bodyid[gid])):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if name == "_floor":
            continue
        pos = np.asarray(data.geom_xpos[gid], dtype=float)
        r = float(model.geom_rbound[gid])
        lo = np.minimum(lo, pos - r)
        hi = np.maximum(hi, pos + r)
        n_used += 1
    if not n_used or not np.all(np.isfinite(lo)):
        info["camera_fit_skipped"] = "no geoms in the subtree"
        return info
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "probe")
    if cid < 0:
        info["camera_fit_skipped"] = "no camera named 'probe'"
        return info
    p0 = np.asarray(model.cam_pos[cid], dtype=float).copy()
    direction = p0 - center
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        info["camera_fit_skipped"] = "camera sits at the object centre"
        return info
    p_new = center + direction / norm * max(float(k) * diag, 0.08)
    model.cam_pos[cid] = p_new
    info.update({"camera_fit_diag": diag, "camera_fit_geoms": n_used,
                 "camera_fit_p0": p0.tolist(), "camera_fit_p_new": p_new.tolist()})
    return info


def measure_one(world_xml, body, nworld, steps, out_png=None,
                gl_clamp_order=None, camera_fit=0.0):
    import mujoco
    model = mujoco.MjModel.from_xml_path(world_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera_info = fit_probe_camera(model, data, body, camera_fit)
    cpu = cpu_render(model, data)
    sim, warp_img = mjwarp_step_and_render(
        model, data, nworld, steps, gl_clamp_order=gl_clamp_order)

    # step the CPU copy the same number of steps so the two images are of the
    # SAME state -- 渲染差 in CONTEXT.md is defined on the same state, and
    # rendering two different states and calling the difference a render gap is
    # a mistake this repo has a word for
    for _ in range(steps):
        mujoco.mj_step(model, data)
    cpu_after = cpu_render(model, data)
    _, warp_after = mjwarp_step_and_render(
        model, data, nworld, 0, gl_clamp_order=gl_clamp_order)

    a = cpu_after.astype(np.float64)
    b = warp_after.astype(np.float64)
    mae_id = float(np.abs(a - b).mean())
    mae_vflip = float(np.abs(a - b[::-1]).mean())

    # ⚠ The whole-image MAE is NOT the render gap of this asset. Measured
    # 2026-08-19 over 18 probe images (12 YCB + 6 LIBERO): the BACKGROUND MAE is
    # 33.66-33.67 in every single one -- MuJoCo's CPU renderer paints the
    # background near black (mean 0.5-4.4) and MJWarp's ray tracer paints it
    # ambient grey (mean 33.4-37.0). The object covers 1.2-11.4% of the frame,
    # so 97% of a whole-image MAE is that one constant, and every asset scores
    # ~33 whatever its geometry does. Comparing assets on it is comparing them
    # on the background.
    #
    # Background = pixels where BOTH renderers sit at their own modal colour.
    # Derived from the images rather than assumed, because "black" is only the
    # CPU convention and hardcoding it would bake in the very asymmetry this
    # is meant to remove.
    def _modal(x):
        v, c = np.unique(x.reshape(-1, 3).astype(np.uint8), axis=0, return_counts=True)
        return v[c.argmax()].astype(np.float64)
    is_bg = ((np.abs(a - _modal(a)).max(-1) < 12) &
             (np.abs(b - _modal(b)).max(-1) < 12))
    per_px = np.abs(a - b).mean(-1)
    mae_obj = float(per_px[~is_bg].mean()) if (~is_bg).any() else float("nan")
    mae_bg = float(per_px[is_bg].mean()) if is_bg.any() else float("nan")
    obj_frac = float((~is_bg).mean())
    visual_geom_ids = np.flatnonzero(np.asarray(model.geom_group) == 1)
    visual_mat_ids = np.asarray(model.geom_matid)[visual_geom_ids]
    has_texture = any(
        mat_id >= 0 and np.any(np.asarray(model.mat_texid)[mat_id] >= 0)
        for mat_id in visual_mat_ids)
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    mesh_ids = [int(model.geom_dataid[gid]) for gid in visual_geom_ids
                if int(model.geom_type[gid]) == mesh_type]
    has_uv = bool(mesh_ids) and all(int(model.mesh_texcoordnum[mid]) > 0
                                    for mid in mesh_ids)
    if out_png:
        try:
            from PIL import Image
            Image.fromarray(np.concatenate([cpu_after, warp_after], axis=1)).save(out_png)
        except Exception:
            pass
    return {"body": body, "world": world_xml, **sim, **camera_info,
            "has_texture": bool(has_texture), "has_uv": bool(has_uv),
            "cpu_std": float(cpu_after.std()), "mjwarp_std": float(warp_after.std()),
            "mae_identity": mae_id, "mae_vflip": mae_vflip,
            "mae_object": mae_obj, "mae_background": mae_bg,
            "object_pixel_fraction": obj_frac,
            "cpu_mean": float(a.mean()), "mjwarp_mean": float(b.mean()),
            "cpu_initial_std": float(cpu.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="*", default=[],
                    help="probe world XMLs for the ingested assets")
    ap.add_argument("--baseline", nargs="+", default=[],
                    help="probe world XMLs for LIBERO baseline assets (the floor)")
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png-dir", default="")
    ap.add_argument("--gate-baseline", action="store_true",
                    help="also adjudicate each baseline row against this run's floor")
    ap.add_argument("--camera-fit", type=float, default=0.0,
                    help="probe-camera distance = max(K*object_diagonal, 0.08) m; 0 keeps the world file camera untouched")
    a = ap.parse_args()
    if not a.worlds and not a.baseline:
        ap.error("provide --worlds and/or --baseline")

    gl_clamp_order = requested_gl_clamp_order()
    _RENDER_CALLS.update(stock=0, gl_clamp=0)
    renderer_provenance = prepare_renderer(gl_clamp_order)
    print(
        f"[verify-render] requested gl_clamp_order={int(gl_clamp_order)} "
        f"implementation={renderer_provenance['implementation']} "
        f"source_sha256={renderer_provenance['source_sha256']}",
        flush=True,
    )

    def body_of(p):
        return os.path.basename(p).replace("_world.xml", "")

    base, assets, errors = [], [], []
    for label, paths, sink in (("baseline", a.baseline, base), ("asset", a.worlds, assets)):
        for w in paths:
            try:
                png = (os.path.join(a.png_dir, f"{body_of(w)}_cpu_vs_mjwarp.png")
                       if a.png_dir else None)
                if png:
                    os.makedirs(a.png_dir, exist_ok=True)
                r = measure_one(
                    w, body_of(w), a.nworld, a.steps, png,
                    gl_clamp_order=gl_clamp_order, camera_fit=a.camera_fit)
                r["role"] = label
                sink.append(r)
                print(f"  [{label}] {r['body']:<28} finite={r['finite']} "
                      f"cpu_std={r['cpu_std']:.2f} mjw_std={r['mjwarp_std']:.2f} "
                      f"MAE all={r['mae_identity']:.2f} bg={r['mae_background']:.2f} "
                      f"OBJ={r['mae_object']:.2f} (obj {100*r['object_pixel_fraction']:.1f}% px) "
                      f"vflip={r['mae_vflip']:.2f}",
                      flush=True)
            except Exception as exc:                               # noqa: BLE001
                print(f"  [{label}] {body_of(w)}: {type(exc).__name__}: {exc}", flush=True)
                errors.append((w, f"{type(exc).__name__}: {exc}"))

    # the floor is the worst BASELINE asset on the same criterion, in this rig,
    # in this run -- see the docstring and the background note above
    floor = max((r["mae_object"] for r in base), default=None)
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    import asset_gates as AG
    expected_key = "gl_clamp" if gl_clamp_order else "stock"
    unexpected_key = "stock" if gl_clamp_order else "gl_clamp"
    if _RENDER_CALLS[expected_key] < 1 or _RENDER_CALLS[unexpected_key] != 0:
        errors.append((
            "<renderer-dispatch>",
            "selected renderer did not exclusively execute: "
            f"expected={expected_key}, calls={dict(_RENDER_CALLS)}",
        ))
    simulation_verdicts = {}
    for r in base + assets:
        verdict = simulation_verdict(r)
        simulation_verdicts[r["body"]] = verdict
        print(
            f"  [{'PASS' if verdict['passed'] else 'FAIL'}] simulate "
            f"{r['body']:<26} {verdict['detail']}",
            flush=True,
        )

    verdicts = {}
    targets = assets + (base if a.gate_baseline else [])
    for r in targets:
        g = AG.check_render(
            has_texture=r["has_texture"], has_uv=r["has_uv"],
            cpu_image_std=r["cpu_std"], mjwarp_image_std=r["mjwarp_std"],
            render_mae=r["mae_object"], baseline_mae_max=floor,
            baseline_assets=[x["body"] for x in base])
        verdicts[r["body"]] = {"passed": g.passed, "detail": g.detail,
                               "measured": g.measured}
        print(f"  [{'PASS' if g.passed else 'FAIL'}] render {r['body']:<28} {g.detail}",
              flush=True)
    suite = AG.gate_suite_manifest()
    json.dump({"baseline": base, "assets": assets, "baseline_mae_max": floor,
               "simulation_gate": simulation_verdicts,
               "render_gate": verdicts, "errors": errors,
               "gate_baseline": a.gate_baseline,
               "camera_fit": a.camera_fit,
               "gate_suite": {"version": suite["version"],
                              "semantic_sha256": suite["actual_semantic_sha256"]},
               "rig": {"nworld": a.nworld, "steps": a.steps,
                       "mujoco_version": mujoco.__version__,
                       "mujoco_warp_version": getattr(mjw, "__version__", "unknown"),
                       "warp_version": getattr(wp, "__version__", "unknown"),
                       "mjwarp_gl_clamp_order": int(gl_clamp_order),
                       "renderer": renderer_provenance,
                       "renderer_runtime_calls": dict(_RENDER_CALLS)}},
              open(a.out, "w"), indent=2)
    print(f"\nbaseline floor (max over {len(base)} LIBERO assets): {floor}")
    print(f"wrote {a.out}")
    failed = [name for name, verdict in verdicts.items() if not verdict["passed"]]
    failed_simulation = [
        name for name, verdict in simulation_verdicts.items()
        if not verdict["passed"]
    ]
    return 1 if errors or failed or failed_simulation else 0


if __name__ == "__main__":
    sys.exit(main())
