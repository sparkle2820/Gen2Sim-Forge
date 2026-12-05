#!/usr/bin/env python3
"""Produce a real `FixtureSet` from both engines at pinned LIBERO states.

Without this `golden_fixtures.py` is a schema nobody fills -- the state
`contracts.py` was in until `assemble_release.py` existed, and
`asset_registry.py` was in for a week. Every foundation module wired only
halfway grows the pile of "declared but never reached".

## What it pins, per case

One LIBERO init state, driven into BOTH engines, and what each returned:
success, reward, proprio, and content hashes of the two camera images. Plus the
render MAE between them, which is what decides whether the case may be pinned
at all.

⚠️ Images are hashed here and written to `--image_root` only if one is given.
They are renders of LIBERO scenes -- derivative works of assets whose licence
was never declared -- so they must not land in the repo. See `NOTICE.md` §2.3.

    python build_golden_fixtures.py --suite libero_spatial --tasks 0,1 \\
        --states 2 --out fixtures/spatial.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from contracts import CodeProvenance, to_policy_frame_cpu, to_policy_frame_mjwarp  # noqa: E402
from golden_fixtures import (  # noqa: E402
    EngineOutputs, FixtureCase, FixtureSet, sha256_array,
)


def _quat2axisangle(quat) -> np.ndarray:
    """robosuite `transform_utils.quat2axisangle`; input (x, y, z, w).

    Duplicated from `build_mjwarp_demo_dataset` rather than imported, because
    importing it pulls that module's heavy top-level imports. ⚠ Two copies of a
    convention is the shape this repo keeps paying for -- if a third appears,
    move it into `contracts.py` next to the proprio layout it belongs to.
    """
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * np.arccos(q[3])) / den


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", default="0", help="comma-separated task ids")
    ap.add_argument("--states", type=int, default=2, help="init states per task")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image_root", help="write the images here (NOT the repo)")
    ap.add_argument("--acknowledge_render_gap",
                    help="reason for pinning a task over the MAE threshold")
    a = ap.parse_args()

    from warp_vec_env import WarpVecEnv, libero_control_substeps, libero_model_and_inits
    from warp_flow_observation import WarpFlowObservation
    from cpu_oracle import render_oracle, check_success

    task_ids = [int(x) for x in a.tasks.split(",")]
    cases = []
    for task_id in task_ids:
        mjm, inits, task, _ = libero_model_and_inits(a.suite, task_id)
        substeps = libero_control_substeps(mjm, 20.0)
        warp_env = WarpVecEnv(mjm, 1, init_states=inits, substeps=substeps)
        warp_obs = WarpFlowObservation(warp_env, resolution=a.resolution)
        cpu_env = render_oracle(task, resolution=a.resolution)

        n = min(a.states, len(inits))
        maes = []
        for idx in range(n):
            state = np.asarray(inits[idx])
            obs_cpu = cpu_env.set_init_state(state)
            mjd = cpu_env.sim.data
            qpos = np.array(mjd.qpos, dtype=np.float64)
            qvel = np.array(mjd.qvel, dtype=np.float64)
            warp_env.set_state(qpos[None, :], qvel[None, :])

            main_t, wrist_t = warp_obs.images()
            to_u8 = lambda x: (x[0].permute(1, 2, 0).cpu().numpy() * 255.0
                               ).round().clip(0, 255).astype(np.uint8)
            w_main = to_policy_frame_mjwarp(to_u8(main_t))
            w_wrist = to_policy_frame_mjwarp(to_u8(wrist_t))
            c_main = to_policy_frame_cpu(obs_cpu["agentview_image"])
            c_wrist = to_policy_frame_cpu(obs_cpu["robot0_eye_in_hand_image"])

            mae = float(np.abs(c_main.astype(int) - w_main.astype(int)).mean())
            maes.append(mae)

            if a.image_root:
                d = os.path.join(a.image_root, a.suite, f"t{task_id}_s{idx}")
                os.makedirs(d, exist_ok=True)
                for nm, img in (("mjwarp_main", w_main), ("mjwarp_wrist", w_wrist),
                                ("cpu_main", c_main), ("cpu_wrist", c_wrist)):
                    np.save(os.path.join(d, nm + ".npy"), img)

            prop = warp_obs.proprio()[0].cpu().numpy().astype(float).tolist()
            # One verdict, from the judge, on the state -- not one per engine.
            verdict = bool(check_success(cpu_env))
            engines = {
                "cpu": EngineOutputs(
                    reward=0.0,
                    # ⚠ axis-angle, NOT the quaternion's first three components.
                    # The first version took `eef_quat[:3]` and the fixture
                    # immediately reported a 2.15 proprio disagreement between
                    # engines at an IDENTICAL pinned state -- which was this bug,
                    # not a divergence. Same conversion the corpus builder uses.
                    proprio=[float(x) for x in
                             np.concatenate([
                                 np.asarray(obs_cpu["robot0_eef_pos"], dtype=np.float64),
                                 _quat2axisangle(obs_cpu["robot0_eef_quat"]),
                                 np.asarray(obs_cpu["robot0_gripper_qpos"],
                                            dtype=np.float64)])],
                    main_image_sha256=sha256_array(c_main),
                    wrist_image_sha256=sha256_array(c_wrist)),
                "mjwarp": EngineOutputs(
                    reward=0.0,
                    proprio=prop,
                    main_image_sha256=sha256_array(w_main),
                    wrist_image_sha256=sha256_array(w_wrist)),
            }
            cases.append(FixtureCase(
                suite=a.suite, task_id=task_id, init_index=idx,
                qpos=qpos.tolist(), qvel=qvel.tolist(), engines=engines,
                success=verdict, render_mae=mae,
                render_gap_acknowledged=a.acknowledge_render_gap))
            print(f"  {a.suite} t{task_id} s{idx}  MAE {mae:6.2f}", flush=True)

        warp_obs.close(); warp_env.close(); cpu_env.close()
        print(f"  {a.suite} t{task_id}: mean MAE {np.mean(maes):.2f}", flush=True)

    fs = FixtureSet(name=os.path.basename(a.out).rsplit(".", 1)[0],
                    cases=cases, code=asdict(CodeProvenance.capture()),
                    image_root=a.image_root)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fs.to_json(a.out)
    FixtureSet.from_json(a.out)          # read back through the same type
    print(f"wrote {a.out}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
