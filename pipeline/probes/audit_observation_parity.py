#!/usr/bin/env python3
"""Audit the observation convention our harness feeds a policy against LIBERO's.

Why this exists
---------------
The frozen Flow+MJWarp closed loop scores ~50% on ``libero_spatial/task0`` while the
same checkpoint scores 86% under the official CPU LIBERO evaluation.  Expert-action
replay through the *same* MJWarp physics and torque OSC passes the official semantic
gate at ``40/40``.

Expert replay is **open loop**: it never reads proprio and never reads an image.  A
policy rollout is **closed loop**: every control step consumes both.  Any mismatch in
how we *construct* the observation is therefore invisible to the expert gate while
being fully capable of degrading a policy rollout.  That is the shape of the bug we
are looking for, and this part of it is testable on CPU alone.

The finding this script measures: STALE vs FRESH
------------------------------------------------
MuJoCo's ``mj_step`` is ``mj_step1`` (forward kinematics, actuation) followed by
``mj_step2`` (integrate).  After it returns, ``qpos``/``qvel`` are the *new* state but
the derived quantities -- ``xpos``, ``xquat``, ``site_xpos``, ``geom_xpos`` and hence
anything rendered -- still describe the state *before* that integration.  They only
catch up on the next ``mj_forward``.

    STALE  = what ``env.step()`` returns.  Derived quantities lag the reported state.
             This is what LIBERO demonstrations were recorded with and what the
             official evaluation feeds the policy.  cp800 was trained and scored 86%
             under this convention.

    FRESH  = what you get after any ``sim.forward()`` refresh, including the
             ``set_init_state([time, qpos, qvel])`` round trip that
             ``CpuMujocoFlowImages`` uses to rebuild observations.

Empirically (libero_spatial/task0, 256x256): a bare ``sim.forward()`` with **zero**
state change (``max|qpos delta| = 0``) moves the agentview image by up to 23/255
levels.  A full round trip is bit-identical to that bare refresh, so no state is
being lost -- the difference is purely stale-vs-fresh.

Consequence
-----------
``CpuMujocoFlowImages`` rebuilds images through the round trip, so it emits FRESH
observations.  The earlier "swap the renderer to CPU MuJoCo" attribution experiment
therefore compared MJWarp-FRESH against CPU-FRESH.  Both are off the distribution the
checkpoint was trained and officially evaluated on.  That experiment cannot rule out
observation domain shift, and its negative result should not be read as doing so.

What this script does not settle
--------------------------------
Whether our MJWarp adapter is itself STALE or FRESH relative to its own split step,
and whether feeding the STALE convention recovers closed-loop success.  Both need the
policy checkpoint and a GPU; see ``diagnose_observation_action_gap.py``.

Runs entirely on CPU MuJoCo.  No GPU, no policy checkpoint, no MJWarp.
Exit code is non-zero when any audited component exceeds its tolerance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from contracts import to_policy_frame_cpu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

# "Same number" tolerances.  Anything above these is a convention difference, not
# floating point noise.
POSITION_TOL = 1e-6
AXIS_ANGLE_TOL = 1e-6
GRIPPER_TOL = 1e-6
IMAGE_TOL = 0  # exact uint8 equality


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--num_states", type=int, default=8)
    parser.add_argument("--settle_steps", type=int, default=10,
                        help="control steps before sampling, so the audit covers "
                             "moving poses where the stale/fresh phase error is real")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--policy_resolution", type=int, default=224,
                        help="also report the delta after the resize the policy sees")
    parser.add_argument("--skip_images", action="store_true")
    parser.add_argument("--emit_images", default=None,
                        help="directory to write stale/fresh/absdiff PNG triplets")
    parser.add_argument("--output", default=None, help="write JSON report here")
    parser.add_argument("--model_seed", type=int, default=0)
    return parser.parse_args()


def quat2axisangle_xyzw(quat) -> np.ndarray:
    """robosuite transform_utils.quat2axisangle; input is (x, y, z, w)."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def quat2axisangle_wxyz(quat) -> np.ndarray:
    """WarpFlowObservation convention: wxyz, no sign canonicalization."""
    quat = np.asarray(quat, dtype=np.float64)
    scalar = float(np.clip(quat[0], -1.0, 1.0))
    den = np.sqrt(max(0.0, 1.0 - scalar * scalar))
    if den < 1e-8:
        return np.zeros(3)
    return quat[1:] * (2.0 * np.arccos(scalar) / den)


def resolve_our_convention(mjm) -> dict:
    """Resolve exactly the ids WarpFlowObservation would pick, from the same model."""
    import mujoco
    from warp_libero_reward import _resolve_manipulator_parts
    from warp_osc_adapter import _auto_eef_site
    from warp_flow_observation import _auto_orientation_body

    resolved_eef, _, resolved_gripper = _resolve_manipulator_parts(mjm, None, None, None)
    eef_site_id = _auto_eef_site(mjm)
    eef_body_id = (int(mjm.site_bodyid[eef_site_id])
                   if eef_site_id is not None else int(resolved_eef))
    orientation_body_id = _auto_orientation_body(mjm, eef_body_id)

    def name_of(obj_type, obj_id):
        return None if obj_id is None else mujoco.mj_id2name(mjm, obj_type, int(obj_id))

    return {
        "eef_site_id": None if eef_site_id is None else int(eef_site_id),
        "eef_site_name": name_of(mujoco.mjtObj.mjOBJ_SITE, eef_site_id),
        "eef_body_id": int(eef_body_id),
        "eef_body_name": name_of(mujoco.mjtObj.mjOBJ_BODY, eef_body_id),
        "orientation_body_id": int(orientation_body_id),
        "orientation_body_name": name_of(mujoco.mjtObj.mjOBJ_BODY, orientation_body_id),
        "gripper_joint_names": [name_of(mujoco.mjtObj.mjOBJ_JOINT, j)
                                for j in resolved_gripper],
        "gripper_qpos_ids": [int(mjm.jnt_qposadr[j]) for j in resolved_gripper],
    }


def our_proprio_from_cpu(mjd, conv) -> np.ndarray:
    """Recompute WarpFlowObservation.proprio() from CPU MjData; no GPU needed."""
    if conv["eef_site_id"] is not None:
        position = np.asarray(mjd.site_xpos[conv["eef_site_id"]], dtype=np.float64)
    else:
        position = np.asarray(mjd.xpos[conv["eef_body_id"]], dtype=np.float64)
    axis_angle = quat2axisangle_wxyz(mjd.xquat[conv["orientation_body_id"]])
    gripper = np.asarray([mjd.qpos[i] for i in conv["gripper_qpos_ids"]], dtype=np.float64)
    return np.concatenate((position, axis_angle, gripper))


def official_proprio(obs) -> np.ndarray:
    return np.concatenate((
        np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
        quat2axisangle_xyzw(obs["robot0_eef_quat"]),
        np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
    ))


def flip180(image) -> np.ndarray:
    """get_libero_image / get_libero_wrist_image preprocessing."""
    return to_policy_frame_cpu(image)


def resize_nearest(image, size) -> np.ndarray:
    src = np.asarray(image)
    if src.shape[0] == size and src.shape[1] == size:
        return src
    rows = (np.arange(size) * src.shape[0] // size).clip(0, src.shape[0] - 1)
    cols = (np.arange(size) * src.shape[1] // size).clip(0, src.shape[1] - 1)
    return src[rows][:, cols]


def summarize(values) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return {"max": None, "mean": None, "count": 0}
    return {"max": float(np.max(np.abs(array))),
            "mean": float(np.mean(np.abs(array))),
            "count": int(array.size)}


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "glx")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    inits = np.asarray(suite.get_task_init_states(args.task_id), dtype=np.float32)
    bddl = os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)

    env = OffScreenRenderEnv(bddl_file_name=bddl,
                             camera_heights=args.resolution,
                             camera_widths=args.resolution)
    env.seed(args.model_seed)
    env.reset()

    sim = env.env.sim
    mjm, mjd = sim.model._model, sim.data._data
    conv = resolve_our_convention(mjm)

    num_states = int(min(args.num_states, inits.shape[0]))
    report = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_language": task.language,
        "num_states": num_states,
        "settle_steps": args.settle_steps,
        "resolution": args.resolution,
        "policy_resolution": args.policy_resolution,
        "our_convention": conv,
        "tolerances": {"position": POSITION_TOL, "axis_angle": AXIS_ANGLE_TOL,
                       "gripper": GRIPPER_TOL, "image_max_abs_diff": IMAGE_TOL},
        "per_state": [],
    }

    acc = {k: [] for k in ("position", "axis_angle", "gripper",
                           "image_main", "image_wrist",
                           "image_main_policy_res", "image_wrist_policy_res",
                           "roundtrip_vs_forward", "qpos_change_on_forward")}

    zero_action = np.zeros(7, dtype=np.float64)
    zero_action[-1] = -1.0  # keep the gripper open while settling

    emit_dir = Path(args.emit_images) if args.emit_images else None
    if emit_dir:
        emit_dir.mkdir(parents=True, exist_ok=True)

    for state_index in range(num_states):
        env.set_init_state(inits[state_index])
        obs = None
        for _ in range(args.settle_steps):
            obs, _, _, _ = env.step(zero_action)

        # ---- STALE side: exactly what the official eval loop hands the policy ----
        stale_proprio = official_proprio(obs)
        entry = {"state_index": state_index}

        if not args.skip_images:
            stale_main = flip180(obs["agentview_image"])
            stale_wrist = flip180(obs["robot0_eye_in_hand_image"])

        qpos_before = mjd.qpos.copy()

        # ---- FRESH side: a bare forward refresh, with no state change at all ----
        sim.forward()
        env.env._update_observables(force=True)
        fresh_obs = env.env._get_observations()
        qpos_change = float(np.max(np.abs(mjd.qpos - qpos_before)))
        acc["qpos_change_on_forward"].append(qpos_change)

        fresh_proprio = official_proprio(fresh_obs)
        our_fresh = our_proprio_from_cpu(mjd, conv)

        delta = fresh_proprio - stale_proprio
        acc["position"].append(delta[0:3])
        acc["axis_angle"].append(delta[3:6])
        acc["gripper"].append(delta[6:8])

        entry.update({
            "qpos_change_on_forward": qpos_change,
            "stale_proprio": stale_proprio.tolist(),
            "fresh_proprio": fresh_proprio.tolist(),
            "stale_to_fresh_delta": delta.tolist(),
            # Cross-check that our adapter convention agrees with robosuite's on the
            # same (fresh) state, so a mismatch here is a *frame* bug, not phase.
            "our_fresh_vs_robosuite_fresh": (our_fresh - fresh_proprio).tolist(),
        })

        if not args.skip_images:
            fresh_main = flip180(fresh_obs["agentview_image"])
            fresh_wrist = flip180(fresh_obs["robot0_eye_in_hand_image"])

            # And confirm the set_init_state round trip is equivalent to that bare
            # refresh, i.e. no state is lost by the flattened round trip.
            flat = np.concatenate((np.zeros(1), mjd.qpos.copy(), mjd.qvel.copy()))
            rt_obs = env.set_init_state(flat)
            rt_main = flip180(rt_obs["agentview_image"])
            rt_vs_fresh = int(np.max(np.abs(rt_main.astype(np.int32)
                                            - fresh_main.astype(np.int32))))
            acc["roundtrip_vs_forward"].append(rt_vs_fresh)

            dm = int(np.max(np.abs(fresh_main.astype(np.int32)
                                   - stale_main.astype(np.int32))))
            dw = int(np.max(np.abs(fresh_wrist.astype(np.int32)
                                   - stale_wrist.astype(np.int32))))
            acc["image_main"].append(dm)
            acc["image_wrist"].append(dw)

            pm = int(np.max(np.abs(
                resize_nearest(fresh_main, args.policy_resolution).astype(np.int32)
                - resize_nearest(stale_main, args.policy_resolution).astype(np.int32))))
            pw = int(np.max(np.abs(
                resize_nearest(fresh_wrist, args.policy_resolution).astype(np.int32)
                - resize_nearest(stale_wrist, args.policy_resolution).astype(np.int32))))
            acc["image_main_policy_res"].append(pm)
            acc["image_wrist_policy_res"].append(pw)

            entry.update({
                "image_main_stale_vs_fresh": dm,
                "image_wrist_stale_vs_fresh": dw,
                "image_main_policy_res": pm,
                "image_wrist_policy_res": pw,
                "roundtrip_vs_forward": rt_vs_fresh,
                "image_main_changed_pixel_fraction": float(np.mean(
                    fresh_main.astype(np.int32) != stale_main.astype(np.int32))),
                "image_wrist_changed_pixel_fraction": float(np.mean(
                    fresh_wrist.astype(np.int32) != stale_wrist.astype(np.int32))),
            })

            if emit_dir:
                try:
                    import imageio.v2 as imageio
                    for tag, stale_img, fresh_img in (
                        ("agentview", stale_main, fresh_main),
                        ("wrist", stale_wrist, fresh_wrist),
                    ):
                        d = np.abs(fresh_img.astype(np.int32)
                                   - stale_img.astype(np.int32)).astype(np.uint8)
                        strip = np.concatenate([stale_img, fresh_img, d], axis=1)
                        imageio.imwrite(
                            emit_dir / f"state{state_index:02d}_{tag}_stale_fresh_diff.png",
                            strip)
                except Exception as exc:  # imageio is optional
                    entry["emit_images_error"] = f"{type(exc).__name__}: {exc}"

        report["per_state"].append(entry)

    report["summary"] = {key: summarize(values) for key, values in acc.items() if values}

    checks = {
        # The round trip must lose nothing; this validates CpuMujocoFlowImages itself.
        "roundtrip_is_lossless":
            report["summary"].get("roundtrip_vs_forward", {"max": 0})["max"] == 0,
        # forward() must not move the state; proves the delta below is pure phase.
        "forward_does_not_move_state":
            report["summary"]["qpos_change_on_forward"]["max"] == 0.0,
        # These are EXPECTED TO FAIL.  Their failure is the finding.
        "position_stale_equals_fresh":
            report["summary"]["position"]["max"] <= POSITION_TOL,
        "axis_angle_stale_equals_fresh":
            report["summary"]["axis_angle"]["max"] <= AXIS_ANGLE_TOL,
        "gripper_stale_equals_fresh":
            report["summary"]["gripper"]["max"] <= GRIPPER_TOL,
    }
    if not args.skip_images:
        checks["image_main_stale_equals_fresh"] = \
            report["summary"]["image_main"]["max"] <= IMAGE_TOL
        checks["image_wrist_stale_equals_fresh"] = \
            report["summary"]["image_wrist"]["max"] <= IMAGE_TOL
    report["checks"] = checks
    report["parity_pass"] = all(checks.values())
    report["conclusion"] = (
        "STALE and FRESH observations differ while the state does not. The official "
        "LIBERO eval feeds STALE; CpuMujocoFlowImages emits FRESH. Any attribution "
        "experiment that swapped only the renderer compared FRESH against FRESH and "
        "cannot rule out observation domain shift."
        if not report["parity_pass"] else
        "STALE and FRESH agree within tolerance on this task."
    )

    env.close()

    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    print(f"task           : {args.suite}/task{args.task_id} — {task.language}")
    print(f"states audited : {num_states} (settle {args.settle_steps} control steps)")
    print("our adapter resolves:")
    print(f"  eef site         : {conv['eef_site_name']}")
    print(f"  orientation body : {conv['orientation_body_name']}")
    print(f"  gripper joints   : {conv['gripper_joint_names']}")
    print()
    print("state movement caused by the forward() refresh:")
    s = report["summary"]["qpos_change_on_forward"]
    print(f"  max|qpos delta|  = {s['max']:.3e}   <- must be 0; proves it is pure phase")
    print()
    print("STALE (official eval) -> FRESH (our CPU oracle) deltas:")
    for key, unit in (("position", "m"), ("axis_angle", "rad"), ("gripper", "m")):
        s = report["summary"][key]
        print(f"  {key:<12s} max={s['max']:.6e} {unit:<4s} mean={s['mean']:.6e}")
    if not args.skip_images:
        for key in ("image_main", "image_wrist",
                    "image_main_policy_res", "image_wrist_policy_res"):
            s = report["summary"][key]
            print(f"  {key:<24s} max={s['max']:.0f}  mean={s['mean']:.1f}  (uint8 levels)")
        s = report["summary"]["roundtrip_vs_forward"]
        print(f"  {'roundtrip_vs_forward':<24s} max={s['max']:.0f}"
              f"   <- must be 0; proves no state is lost")
    print()
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nparity_pass = {report['parity_pass']}")
    print(f"\n{report['conclusion']}")
    if args.output:
        print(f"\nreport -> {args.output}")
    return 0 if report["parity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
