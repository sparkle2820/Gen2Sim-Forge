#!/usr/bin/env python3
"""Component-by-component fidelity audit of the MJWarp renderer against MuJoCo's.

Why this and not another vision adapter
---------------------------------------
The attribution ladder localized the closed-loop success loss to the MJWarp renderer
(swapping only the renderer cost -50/-64 pp, p=1.6e-6/4.7e-10, while MJWarp *physics*
under CPU images scored 92-94%).  The first response was to distil MJWarp features onto
CPU features.  That approach is wrong for this pipeline:

  * a distilled adapter is tied to one frozen checkpoint and must be retrained for
    every new one (cp800 -> cp1400 -> cp2000);
  * it is useless for the thing MJWarp exists for -- **online RL** -- because the
    policy changes every iteration, so the adapter chases a moving target and the
    policy can learn to exploit it;
  * it hides the defect instead of removing it.

The pipeline's purpose is a reusable MuJoCo(authoritative semantics) + MJWarp(parallel
GPU rollout) coexistence stack.  A renderer that disagrees with MuJoCo on ~95% of
agentview and ~98% of wrist pixels is a **renderer fidelity defect**.  Fixing it is
checkpoint-independent, works for online RL, and is what actually belongs in the
deliverable.

Audit order: geometry first
---------------------------
If the cameras do not agree geometrically, every downstream comparison (lighting,
material, colour) is meaningless because it would be comparing different viewpoints.
So the audit is staged and stops being informative if an earlier stage fails:

  1. GEOMETRY   camera pose / fovy / resolution / flip convention, read from both
                engines, plus the best rigid pixel shift between paired images.
  2. EXPOSURE   per-channel affine (gain, bias) fit -- gamma / tone mapping / exposure.
  3. SHADOW     is the residual concentrated in dark regions? MJWarp shadows are an
                explicit option (`mjwarp_use_shadows`), so this is directly actionable.
  4. EDGE       is the residual concentrated on image edges (geometry/aliasing) or
                spread over flat regions (shading/material)?

Every stage reports **how much of the total error it explains**, so the output ranks
candidate root causes instead of just listing differences.

Consumes the exact-state paired images produced by collect_mjwarp_vision_pairs.py --
no re-rendering required, so this is cheap and repeatable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

CAMERAS = ("agentview", "robot0_eye_in_hand")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", required=True,
                        help="pairs.h5 files from collect_mjwarp_vision_pairs.py")
    parser.add_argument("--suite", default="libero_spatial",
                        help="suite used for the camera-parameter readout")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=64,
                        help="samples per pair file used for the pixel statistics")
    parser.add_argument("--max_shift", type=int, default=6,
                        help="search radius in pixels for the rigid-shift fit")
    parser.add_argument("--skip_camera_readout", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Stage 1: geometry
# --------------------------------------------------------------------------- #
def read_camera_parameters(suite: str, task_id: int) -> dict:
    """Read the camera definitions both renderers are supposed to be using.

    Both engines compile the same MJCF, so any disagreement here is a *convention*
    difference (fovy meaning, aspect handling, near/far, up-axis) rather than a
    difference in the scene.
    """
    import mujoco
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    suite_obj = benchmark.get_benchmark_dict()[suite]()
    task = suite_obj.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)
    env = ControlEnv(bddl_file_name=bddl, controller="OSC_POSE", control_freq=20,
                     use_camera_obs=False, has_offscreen_renderer=False,
                     ignore_done=True)
    env.reset()
    mjm = env.env.sim.model._model

    out = {"model_cameras": {}, "lights": [], "global": {}}
    for name in CAMERAS:
        cam_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id < 0:
            out["model_cameras"][name] = {"error": "camera not found"}
            continue
        out["model_cameras"][name] = {
            "id": int(cam_id),
            "pos": [float(v) for v in mjm.cam_pos[cam_id]],
            "quat": [float(v) for v in mjm.cam_quat[cam_id]],
            "fovy_deg": float(mjm.cam_fovy[cam_id]),
            "mode": int(mjm.cam_mode[cam_id]),
            "resolution": [int(v) for v in mjm.cam_resolution[cam_id]]
            if hasattr(mjm, "cam_resolution") else None,
            # Non-zero intrinsics mean the model overrides fovy; a renderer that
            # ignores them would be geometrically wrong.
            "intrinsic": [float(v) for v in mjm.cam_intrinsic[cam_id]]
            if hasattr(mjm, "cam_intrinsic") else None,
            "sensorsize": [float(v) for v in mjm.cam_sensorsize[cam_id]]
            if hasattr(mjm, "cam_sensorsize") else None,
        }
    for light_id in range(int(mjm.nlight)):
        out["lights"].append({
            "id": light_id,
            "pos": [float(v) for v in mjm.light_pos[light_id]],
            "dir": [float(v) for v in mjm.light_dir[light_id]],
            "directional": int(mjm.light_directional[light_id])
            if hasattr(mjm, "light_directional") else None,
            "castshadow": int(mjm.light_castshadow[light_id]),
            "active": int(mjm.light_active[light_id])
            if hasattr(mjm, "light_active") else None,
            "ambient": [float(v) for v in mjm.light_ambient[light_id]],
            "diffuse": [float(v) for v in mjm.light_diffuse[light_id]],
            "specular": [float(v) for v in mjm.light_specular[light_id]],
        })
    out["global"] = {
        "nlight": int(mjm.nlight),
        "ntexture": int(mjm.ntex) if hasattr(mjm, "ntex") else None,
        "vis_global_offheight": int(mjm.vis.global_.offheight),
        "vis_global_offwidth": int(mjm.vis.global_.offwidth),
        "vis_quality_shadowsize": int(mjm.vis.quality.shadowsize),
        "vis_headlight_ambient": [float(v) for v in mjm.vis.headlight.ambient],
        "vis_headlight_diffuse": [float(v) for v in mjm.vis.headlight.diffuse],
        "vis_headlight_specular": [float(v) for v in mjm.vis.headlight.specular],
        "vis_headlight_active": int(mjm.vis.headlight.active),
        "vis_map_znear": float(mjm.vis.map.znear),
        "vis_map_zfar": float(mjm.vis.map.zfar),
    }
    env.close()
    return out


def best_rigid_shift(cpu: np.ndarray, warp: np.ndarray, max_shift: int) -> dict:
    """Find the integer (dy, dx) shift of `warp` that best matches `cpu`.

    A large improvement from a non-zero shift means the cameras are not aligned --
    a geometry bug that no amount of shading correction can fix.  A best shift of
    (0, 0) rules geometry out as a *translation* effect (it cannot rule out rotation
    or fovy, which the camera readout covers).
    """
    cpu_f = cpu.astype(np.float32)
    warp_f = warp.astype(np.float32)
    h, w = cpu_f.shape[:2]
    m = max_shift
    base = float(np.abs(cpu_f[m:h - m, m:w - m] - warp_f[m:h - m, m:w - m]).mean())
    best = {"dy": 0, "dx": 0, "mae": base}
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            shifted = warp_f[m + dy:h - m + dy, m + dx:w - m + dx]
            mae = float(np.abs(cpu_f[m:h - m, m:w - m] - shifted).mean())
            if mae < best["mae"]:
                best = {"dy": dy, "dx": dx, "mae": mae}
    best["mae_at_zero_shift"] = base
    best["improvement_fraction"] = (base - best["mae"]) / base if base else 0.0
    return best


# --------------------------------------------------------------------------- #
# Stage 2: exposure / colour
# --------------------------------------------------------------------------- #
def affine_fit(cpu: np.ndarray, warp: np.ndarray) -> dict:
    """Least-squares per-channel gain/bias mapping warp -> cpu.

    If a global affine explains most of the error, the defect is exposure, gamma or
    tone mapping -- a configuration fix, not a geometry or material fix.
    """
    cpu_f = cpu.astype(np.float64)
    warp_f = warp.astype(np.float64)
    base = float(np.abs(cpu_f - warp_f).mean())
    per_channel, corrected = [], np.empty_like(warp_f)
    for c in range(cpu_f.shape[-1]):
        x = warp_f[..., c].ravel()
        y = cpu_f[..., c].ravel()
        A = np.stack([x, np.ones_like(x)], axis=1)
        (gain, bias), *_ = np.linalg.lstsq(A, y, rcond=None)
        per_channel.append({"channel": c, "gain": float(gain), "bias": float(bias)})
        corrected[..., c] = np.clip(gain * warp_f[..., c] + bias, 0, 255)
    residual = float(np.abs(cpu_f - corrected).mean())
    return {
        "per_channel": per_channel,
        "mae_before": base,
        "mae_after": residual,
        "explained_fraction": (base - residual) / base if base else 0.0,
    }


# --------------------------------------------------------------------------- #
# Stages 3-4: where does the residual live
# --------------------------------------------------------------------------- #
def residual_localisation(cpu: np.ndarray, warp: np.ndarray) -> dict:
    """Split the residual by scene brightness (shadow) and by edge-ness (geometry)."""
    cpu_g = cpu.astype(np.float32).mean(axis=-1)
    warp_g = warp.astype(np.float32).mean(axis=-1)
    err = np.abs(cpu_g - warp_g)

    # Shadow hypothesis: error concentrated where the CPU image is dark.
    dark = cpu_g < np.percentile(cpu_g, 25)
    bright = cpu_g > np.percentile(cpu_g, 75)

    # Geometry/aliasing hypothesis: error concentrated on CPU-image edges.
    gy = np.abs(np.diff(cpu_g, axis=0, prepend=cpu_g[:1]))
    gx = np.abs(np.diff(cpu_g, axis=1, prepend=cpu_g[:, :1]))
    grad = gy + gx
    edge = grad > np.percentile(grad, 90)
    flat = grad < np.percentile(grad, 50)

    total = float(err.sum()) or 1.0
    return {
        "mae_overall": float(err.mean()),
        "mae_dark_quartile": float(err[dark].mean()),
        "mae_bright_quartile": float(err[bright].mean()),
        "dark_over_bright_ratio": float(err[dark].mean() / max(err[bright].mean(), 1e-9)),
        "mae_on_edges_top10pct": float(err[edge].mean()),
        "mae_on_flat_bottom50pct": float(err[flat].mean()),
        "edge_over_flat_ratio": float(err[edge].mean() / max(err[flat].mean(), 1e-9)),
        # Fraction of total absolute error contributed by the top-10% edge pixels
        # (which are only 10% of the pixels, so >0.10 means concentration).
        "edge_share_of_total_error": float(err[edge].sum() / total),
    }


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import h5py

    report = {"pairs": [str(p) for p in args.pairs],
              "max_samples_per_file": args.max_samples,
              "stages": {}}

    if not args.skip_camera_readout:
        print("=== stage 1a: camera / light parameters as compiled from the MJCF ===")
        cams = read_camera_parameters(args.suite, args.task_id)
        report["stages"]["camera_parameters"] = cams
        for name, info in cams["model_cameras"].items():
            if "error" in info:
                print(f"  {name}: {info['error']}")
                continue
            print(f"  {name}: fovy={info['fovy_deg']:.3f} deg  mode={info['mode']}")
            print(f"    pos={np.round(info['pos'], 5).tolist()}")
            print(f"    quat={np.round(info['quat'], 5).tolist()}")
            if info.get("intrinsic") and any(info["intrinsic"]):
                print(f"    !! intrinsic override present: {info['intrinsic']} "
                      f"-- a renderer ignoring this is geometrically wrong")
            if info.get("sensorsize") and any(info["sensorsize"]):
                print(f"    !! sensorsize present: {info['sensorsize']}")
        g = cams["global"]
        print(f"  lights={g['nlight']}  headlight_active={g['vis_headlight_active']}  "
              f"shadowsize={g['vis_quality_shadowsize']}")
        print(f"  znear={g['vis_map_znear']} zfar={g['vis_map_zfar']}")
        shadow_casters = [l["id"] for l in cams["lights"] if l["castshadow"]]
        print(f"  shadow-casting lights: {shadow_casters}")
        print()

    per_camera = {name: {"shift": [], "affine": [], "localisation": []}
                  for name in CAMERAS}
    sample_total = 0
    for path in args.pairs:
        with h5py.File(path, "r") as handle:
            n = min(args.max_samples, handle["cpu_images"].shape[0])
            cpu = np.asarray(handle["cpu_images"][:n])
            warp = np.asarray(handle["mjwarp_images"][:n])
        # The collector stores CPU already flipped 180 and MJWarp raw; the policy
        # applies hflip to MJWarp. Match that here so we compare what the policy sees.
        warp = warp[:, :, :, ::-1, :]
        sample_total += n
        for cam_index, name in enumerate(CAMERAS):
            for s in range(n):
                c = cpu[s, cam_index]
                w = warp[s, cam_index]
                per_camera[name]["shift"].append(
                    best_rigid_shift(c, w, args.max_shift))
                per_camera[name]["affine"].append(affine_fit(c, w))
                per_camera[name]["localisation"].append(residual_localisation(c, w))

    print(f"=== pixel statistics over {sample_total} paired states ===")
    summary = {}
    for name in CAMERAS:
        shifts = per_camera[name]["shift"]
        affines = per_camera[name]["affine"]
        locs = per_camera[name]["localisation"]

        dy = np.array([s["dy"] for s in shifts])
        dx = np.array([s["dx"] for s in shifts])
        shift_gain = float(np.mean([s["improvement_fraction"] for s in shifts]))
        zero_shift_fraction = float(np.mean((dy == 0) & (dx == 0)))
        affine_gain = float(np.mean([a["explained_fraction"] for a in affines]))
        gains = np.array([[c["gain"] for c in a["per_channel"]] for a in affines])
        biases = np.array([[c["bias"] for c in a["per_channel"]] for a in affines])

        entry = {
            "mae_raw": float(np.mean([a["mae_before"] for a in affines])),
            "geometry_shift": {
                "modal_dy": int(np.bincount(dy - dy.min()).argmax() + dy.min()),
                "modal_dx": int(np.bincount(dx - dx.min()).argmax() + dx.min()),
                "fraction_best_at_zero_shift": zero_shift_fraction,
                "mean_error_reduction_from_shift": shift_gain,
            },
            "exposure_affine": {
                "mean_gain_per_channel": gains.mean(axis=0).tolist(),
                "mean_bias_per_channel": biases.mean(axis=0).tolist(),
                "mean_error_explained": affine_gain,
                "mae_after": float(np.mean([a["mae_after"] for a in affines])),
            },
            "residual_localisation": {
                k: float(np.mean([l[k] for l in locs])) for k in locs[0]
            },
        }
        summary[name] = entry

        print(f"\n  [{name}]  raw MAE = {entry['mae_raw']:.2f} / 255")
        gs = entry["geometry_shift"]
        print(f"    geometry : modal shift = ({gs['modal_dy']}, {gs['modal_dx']}) px, "
              f"{gs['fraction_best_at_zero_shift']*100:.0f}% of frames best at (0,0), "
              f"shift explains {gs['mean_error_reduction_from_shift']*100:.1f}%")
        ea = entry["exposure_affine"]
        print(f"    exposure : gain={np.round(ea['mean_gain_per_channel'],4).tolist()} "
              f"bias={np.round(ea['mean_bias_per_channel'],2).tolist()}")
        print(f"               affine explains {ea['mean_error_explained']*100:.1f}% "
              f"(MAE {entry['mae_raw']:.2f} -> {ea['mae_after']:.2f})")
        rl = entry["residual_localisation"]
        print(f"    shadow   : dark/bright error ratio = "
              f"{rl['dark_over_bright_ratio']:.2f}")
        print(f"    edges    : edge/flat error ratio = {rl['edge_over_flat_ratio']:.2f}, "
              f"top-10% edge pixels carry {rl['edge_share_of_total_error']*100:.0f}% "
              f"of total error")

    report["stages"]["pixel_statistics"] = summary

    # Rank the hypotheses so the output is actionable rather than descriptive.
    verdicts = []
    for name, entry in summary.items():
        gs, ea, rl = (entry["geometry_shift"], entry["exposure_affine"],
                      entry["residual_localisation"])
        if gs["mean_error_reduction_from_shift"] > 0.15:
            verdicts.append(f"{name}: GEOMETRY -- a rigid shift of "
                            f"({gs['modal_dy']},{gs['modal_dx']}) px removes "
                            f"{gs['mean_error_reduction_from_shift']*100:.0f}% of the "
                            f"error; camera pose/fovy must be reconciled first")
        elif ea["mean_error_explained"] > 0.5:
            verdicts.append(f"{name}: EXPOSURE/GAMMA -- a global per-channel affine "
                            f"explains {ea['mean_error_explained']*100:.0f}%; "
                            f"gain={np.round(ea['mean_gain_per_channel'],3).tolist()}")
        elif rl["dark_over_bright_ratio"] > 1.5:
            verdicts.append(f"{name}: SHADOW/LIGHTING -- error is "
                            f"{rl['dark_over_bright_ratio']:.1f}x larger in dark "
                            f"regions; check mjwarp_use_shadows and light setup")
        elif rl["edge_share_of_total_error"] > 0.30:
            verdicts.append(f"{name}: EDGES/ALIASING -- top-10% edge pixels carry "
                            f"{rl['edge_share_of_total_error']*100:.0f}% of the error; "
                            f"sampling/antialiasing rather than shading")
        else:
            verdicts.append(f"{name}: DIFFUSE SHADING/MATERIAL -- error is spread "
                            f"over flat regions and not explained by geometry, "
                            f"exposure or shadows")
    report["verdicts"] = verdicts
    print("\n=== ranked verdicts ===")
    for v in verdicts:
        print(f"  - {v}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
