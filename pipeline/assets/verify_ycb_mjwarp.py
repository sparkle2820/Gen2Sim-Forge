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
    overflow = int(row.get("overflow", 0))
    passed = bool(row.get("finite", False)) and overflow == 0
    measured = {
        "finite": bool(row.get("finite", False)),
        "overflow": overflow,
        "overflow_by_world": row.get("overflow_by_world"),
        "nconmax_per_world": row.get("nconmax_per_world"),
        "njmax_per_world": row.get("njmax_per_world"),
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
    elif overflow:
        detail = f"MJWarp overflow bitmask={overflow}; increase the recorded per-world capacities"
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
                           cam="probe", gl_clamp_order=None,
                           nconmax_per_world=512, njmax_per_world=512):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    if nworld < 1 or steps < 0:
        raise ValueError("nworld must be positive and steps must be nonnegative")
    if nconmax_per_world < 1 or njmax_per_world < 1:
        raise ValueError("per-world capacities must be positive")
    m = mjw.put_model(model)
    # SDK 3.13 allocates these capacities per world. It derives batch contacts.
    d = mjw.put_data(model, data, nworld=nworld,
                     nconmax=nconmax_per_world, njmax=njmax_per_world)
    for _ in range(steps):
        mjw.step(m, d)
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    finite = bool(np.isfinite(qpos).all() and np.isfinite(qvel).all())
    # SDK 3.13 ORs overflow bits throughout the run; this captures transient
    # overflow without a CPU synchronization on every simulation step.
    overflow_by_world = np.asarray(d.overflow.numpy(), dtype=int)
    overflow = int(np.bitwise_or.reduce(overflow_by_world, initial=0))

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
            "nconmax_per_world": nconmax_per_world,
            "njmax_per_world": njmax_per_world,
            "naconmax_total": int(d.naconmax),
            "overflow": overflow, "overflow_by_world": overflow_by_world.tolist(),
            "contacts_final_total": int(d.nacon.numpy()[0]),
            "constraints_final_by_world": d.nefc.numpy().tolist(),
            "qpos_absmax": float(np.abs(qpos).max()),
            "qvel_absmax": float(np.abs(qvel).max())}, img[0]


def object_aabb(model, data, skip_names=("_floor",)):
    """True world AABB of the object, from each geom's own local AABB.

    `geom_rbound` is the bounding SPHERE radius, and using it as a box half-size
    inflated a 220x16x16 mm screwdriver to a 556 mm diagonal (2.44x), which
    pushed it furthest away and turned it into a false gate-8 FAIL in H1a-3.
    """
    import mujoco
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    used = 0
    for gid in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) in skip_names:
            continue
        centre = np.asarray(model.geom_aabb[gid][:3], dtype=float)
        half = np.asarray(model.geom_aabb[gid][3:], dtype=float)
        rot = np.asarray(data.geom_xmat[gid], dtype=float).reshape(3, 3)
        for s in np.ndindex(2, 2, 2):
            p = data.geom_xpos[gid] + rot @ (centre + half * (np.array(s) * 2 - 1))
            lo = np.minimum(lo, p)
            hi = np.maximum(hi, p)
        used += 1
    if not used or not np.all(np.isfinite(lo)):
        return None, None, 0
    return (lo + hi) / 2.0, float(np.linalg.norm(hi - lo)), used


def object_body(model, body_name):
    """Find the object body by name, else the world child that carries geoms.

    LIBERO assets put the object in a body literally named `object`, so a
    name-only lookup skipped every baseline in H1a-3.
    """
    import mujoco
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid >= 0:
        return bid, "name"
    best, best_n = -1, 0
    for b in range(1, model.nbody):
        if int(model.body_parentid[b]) != 0:
            continue
        n = 0
        for gid in range(model.ngeom):
            p = int(model.geom_bodyid[gid])
            while p > 0:
                if p == b:
                    n += 1
                    break
                p = int(model.body_parentid[p])
        if n > best_n:
            best, best_n = b, n
    if best > 0:
        return best, "fallback"
    return -1, "none"


def fit_probe_camera(model, data, body_name, k=0.0, fill=0.0):
    """Frame the object: distance from the field of view, or the legacy K.

    DEVICE, not criterion: `check_render`'s thresholds are untouched. With both
    `k` and `fill` zero this returns {} and touches no byte of `model.cam_pos`.
    """
    import mujoco
    if not k and not fill:
        return {}
    info = {"camera_fit": float(k), "camera_fill": float(fill)}
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "probe")
    if cid < 0:
        info["camera_fit_skipped"] = "no camera named 'probe'"
        return info
    bid, how = object_body(model, body_name)
    info["camera_body_lookup"] = how
    centre, diag, n_geoms = object_aabb(model, data)
    if centre is None:
        info["camera_fit_skipped"] = "no object geoms"
        return info
    if fill:
        fovy = np.deg2rad(float(model.cam_fovy[cid]))
        dist = diag / (2.0 * fill * np.tan(fovy / 2.0))
    else:
        dist = float(k) * diag
    p0 = np.asarray(model.cam_pos[cid], dtype=float).copy()
    direction = p0 - centre
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        info["camera_fit_skipped"] = "camera sits at the object centre"
        return info
    p_new = centre + direction / norm * max(dist, 0.08)
    model.cam_pos[cid] = p_new
    info.update({"camera_fit_center": centre.tolist(), "camera_fit_dist": float(dist),
                 "camera_fit_diag": diag, "camera_fit_geoms": n_geoms,
                 "camera_fit_p0": p0.tolist(), "camera_fit_p_new": p_new.tolist()})
    return info


def halve_probe_distance(model, camera_info):
    """Move the probe camera to half its current distance (one-shot fallback)."""
    import mujoco
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "probe")
    centre = np.asarray(camera_info["camera_fit_center"], dtype=float)
    p_new = np.asarray(model.cam_pos[cid], dtype=float)
    direction = p_new - centre
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        return {}
    dist = max(norm / 2.0, 0.08)
    model.cam_pos[cid] = centre + direction / norm * dist
    return {"camera_fit_dist_after_refit": float(dist)}


def segment_object_fraction(model, data, width=128, height=128, cam="probe"):
    """Fraction of the frame covered by object geoms, measured by segmentation.

    `cpu_render` shows group 1 only, so the `_floor` plane (group 0) is already
    out of frame; the segmentation makes "which pixels are the object" a
    measurement instead of a colour guess.
    """
    import mujoco
    with mujoco.Renderer(model, height=height, width=width) as r:
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[:] = 0
        opt.geomgroup[1] = 1
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=cam, scene_option=opt)
        seg = np.asarray(r.render())
    geom_ids = seg[..., 0]
    return float((geom_ids >= 0).mean())


def measure_one(world_xml, body, nworld, steps, out_png=None,
                gl_clamp_order=None, camera_fit=0.0, camera_fill=0.0,
                nconmax_per_world=512, njmax_per_world=512):
    import mujoco
    model = mujoco.MjModel.from_xml_path(world_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera_info = fit_probe_camera(model, data, body, camera_fit, camera_fill)

    def render_and_measure():
        cpu = cpu_render(model, data)
        sim, warp_img = mjwarp_step_and_render(
            model, data, nworld, steps, gl_clamp_order=gl_clamp_order,
            nconmax_per_world=nconmax_per_world, njmax_per_world=njmax_per_world)

        # step the CPU copy the same number of steps so the two images are of the
        # SAME state -- the render gap is defined on the same state.
        for _ in range(steps):
            mujoco.mj_step(model, data)
        cpu_after = cpu_render(model, data)
        _, warp_after = mjwarp_step_and_render(
            model, data, nworld, 0, gl_clamp_order=gl_clamp_order,
            nconmax_per_world=nconmax_per_world, njmax_per_world=njmax_per_world)

        a = cpu_after.astype(np.float64)
        b = warp_after.astype(np.float64)
        mae_id = float(np.abs(a - b).mean())
        mae_vflip = float(np.abs(a - b[::-1]).mean())

        # Background = pixels where BOTH renderers sit at their own modal colour.
        def _modal(x):
            v, c = np.unique(x.reshape(-1, 3).astype(np.uint8), axis=0,
                             return_counts=True)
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
                Image.fromarray(np.concatenate([cpu_after, warp_after],
                                               axis=1)).save(out_png)
            except Exception:
                pass
        return {"body": body, "world": world_xml, **sim,
                "has_texture": bool(has_texture), "has_uv": bool(has_uv),
                "cpu_std": float(cpu_after.std()),
                "mjwarp_std": float(warp_after.std()),
                "mae_identity": mae_id, "mae_vflip": mae_vflip,
                "mae_object": mae_obj, "mae_background": mae_bg,
                "object_pixel_fraction": obj_frac,
                "cpu_mean": float(a.mean()), "mjwarp_mean": float(b.mean()),
                "cpu_initial_std": float(cpu.std())}

    row = render_and_measure()
    seg_frac = segment_object_fraction(model, data)
    row["object_fraction_segment"] = seg_frac
    camera_info["camera_refit_applied"] = False
    if camera_fill and seg_frac < 0.01:
        camera_info.update(halve_probe_distance(model, camera_info))
        camera_info["camera_refit_applied"] = True
        camera_info["object_fraction_before_refit"] = seg_frac
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        row = render_and_measure()
        seg_after = segment_object_fraction(model, data)
        row["object_fraction_segment"] = seg_after
        camera_info["object_fraction_after_refit"] = seg_after
    return {**row, **camera_info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="*", default=[],
                    help="probe world XMLs for the ingested assets")
    ap.add_argument("--baseline", nargs="+", default=[],
                    help="probe world XMLs for LIBERO baseline assets (the floor)")
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--nconmax-per-world", type=int, default=512,
                    help="contacts allocated per world; SDK derives the batch capacity")
    ap.add_argument("--njmax-per-world", type=int, default=512,
                    help="constraint capacity per world; set from the target scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png-dir", default="")
    ap.add_argument("--gate-baseline", action="store_true",
                    help="also adjudicate each baseline row against this run's floor")
    ap.add_argument("--camera-fit", type=float, default=0.0,
                    help="DEPRECATED: distance = max(K*object_diagonal, 0.08) m, "
                         "superseded by --camera-fill")
    ap.add_argument("--camera-fill", type=float, default=0.0,
                    help="fraction of frame height the object should fill; "
                         "distance = diag / (2*fill*tan(fovy/2)); 0 = no framing")
    a = ap.parse_args()
    if a.nworld < 1 or a.steps < 0:
        ap.error("--nworld must be positive and --steps must be nonnegative")
    if a.nconmax_per_world < 1 or a.njmax_per_world < 1:
        ap.error("per-world capacities must be positive")
    if not a.worlds and not a.baseline:
        ap.error("provide --worlds and/or --baseline")
    if a.camera_fit and a.camera_fill:
        ap.error("--camera-fit is deprecated; give only --camera-fill")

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
                    gl_clamp_order=gl_clamp_order, camera_fit=a.camera_fit,
                    camera_fill=a.camera_fill,
                    nconmax_per_world=a.nconmax_per_world,
                    njmax_per_world=a.njmax_per_world)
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
               "camera_fill": a.camera_fill,
               "gate_suite": {"version": suite["version"],
                              "semantic_sha256": suite["actual_semantic_sha256"]},
               "rig": {"nworld": a.nworld, "steps": a.steps,
                       "nconmax_per_world": a.nconmax_per_world,
                       "njmax_per_world": a.njmax_per_world,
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
