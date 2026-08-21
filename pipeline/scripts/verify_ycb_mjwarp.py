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
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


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
                           cam="probe"):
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
    mjw.render(m, d, rc)
    mjw.get_rgb(rc, 0, rgb)
    img = (np.clip(rgb.numpy(), 0.0, 1.0) * 255).astype(np.uint8)
    return {"finite": finite, "nworld": nworld, "steps": steps,
            "qpos_absmax": float(np.abs(qpos).max()),
            "qvel_absmax": float(np.abs(qvel).max())}, img[0]


def measure_one(world_xml, body, nworld, steps, out_png=None):
    import mujoco
    model = mujoco.MjModel.from_xml_path(world_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cpu = cpu_render(model, data)
    sim, warp_img = mjwarp_step_and_render(model, data, nworld, steps)

    # step the CPU copy the same number of steps so the two images are of the
    # SAME state -- 渲染差 in CONTEXT.md is defined on the same state, and
    # rendering two different states and calling the difference a render gap is
    # a mistake this repo has a word for
    for _ in range(steps):
        mujoco.mj_step(model, data)
    cpu_after = cpu_render(model, data)
    _, warp_after = mjwarp_step_and_render(model, data, nworld, 0)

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
    if out_png:
        try:
            from PIL import Image
            Image.fromarray(np.concatenate([cpu_after, warp_after], axis=1)).save(out_png)
        except Exception:
            pass
    return {"body": body, "world": world_xml, **sim,
            "cpu_std": float(cpu_after.std()), "mjwarp_std": float(warp_after.std()),
            "mae_identity": mae_id, "mae_vflip": mae_vflip,
            "mae_object": mae_obj, "mae_background": mae_bg,
            "object_pixel_fraction": obj_frac,
            "cpu_mean": float(a.mean()), "mjwarp_mean": float(b.mean()),
            "cpu_initial_std": float(cpu.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", required=True,
                    help="probe world XMLs for the ingested assets")
    ap.add_argument("--baseline", nargs="+", default=[],
                    help="probe world XMLs for LIBERO baseline assets (the floor)")
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png-dir", default="")
    a = ap.parse_args()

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
                r = measure_one(w, body_of(w), a.nworld, a.steps, png)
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
    import asset_gates as AG
    verdicts = {}
    for r in assets:
        g = AG.check_render(
            has_texture=True, has_uv=True,
            cpu_image_std=r["cpu_std"], mjwarp_image_std=r["mjwarp_std"],
            render_mae=r["mae_object"], baseline_mae_max=floor,
            baseline_assets=[x["body"] for x in base])
        verdicts[r["body"]] = {"passed": g.passed, "detail": g.detail,
                               "measured": g.measured}
        print(f"  [{'PASS' if g.passed else 'FAIL'}] render {r['body']:<28} {g.detail}",
              flush=True)
    json.dump({"baseline": base, "assets": assets, "baseline_mae_max": floor,
               "render_gate": verdicts, "errors": errors,
               "nworld": a.nworld, "steps": a.steps},
              open(a.out, "w"), indent=2)
    print(f"\nbaseline floor (max over {len(base)} LIBERO assets): {floor}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
