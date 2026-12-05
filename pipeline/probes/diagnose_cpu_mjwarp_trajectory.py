#!/usr/bin/env python3
"""Locate the first CPU MuJoCo versus MJWarp trajectory divergence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np
import torch
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from flow_mjwarp_frozen_eval import atomic_json_dump
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import MJWARP_COMPATIBILITY_MODES, WarpVecEnv
from cpu_oracle import semantic_oracle


THRESHOLDS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--demo_id", type=int, default=0)
    parser.add_argument("--dataset")
    parser.add_argument("--control_steps", type=int)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--matrix_damping", type=float, default=0.0)
    parser.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    parser.add_argument(
        "--nullspace_reference",
        choices=("current_state", "cpu_robosuite"),
        default="current_state",
    )
    parser.add_argument(
        "--initial_pose_reference",
        choices=("current_state", "cpu_robosuite"),
        default="current_state",
    )
    parser.add_argument(
        "--cpu_controller_cache",
        choices=("refreshed", "official_stale"),
        default="refreshed",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def make_cpu_env(task, control_freq, model_seed):
    """Delegates to the shared CPU adapter (was one of three copies)."""
    return semantic_oracle(task, control_freq=control_freq, seed=model_seed)


def task_and_inits(suite_name, task_id):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    inits = np.asarray(suite.get_task_init_states(task_id), dtype=np.float32)
    return task, inits


def cpu_nullspace_reference(cpu) -> np.ndarray:
    reference = np.asarray(
        cpu.env.robots[0].controller.initial_joint, dtype=np.float32
    )
    if reference.ndim != 1:
        raise RuntimeError(
            f"unexpected robosuite initial_joint shape: {reference.shape}"
        )
    return reference


def names(model, object_type, count):
    return [
        mujoco.mj_id2name(model, object_type, index) or str(index)
        for index in range(count)
    ]


def qpos_label(model, qpos_index):
    for joint_id in range(model.njnt):
        start = int(model.jnt_qposadr[joint_id])
        stop = int(model.jnt_qposadr[joint_id + 1]) if joint_id + 1 < model.njnt else model.nq
        if start <= qpos_index < stop:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            return f"{name or joint_id}[{qpos_index - start}]"
    return str(qpos_index)


def first_crossing(first: dict, metric: str, value: float, location: dict) -> None:
    for threshold in THRESHOLDS:
        key = f"{metric}>={threshold:g}"
        if key not in first and value >= threshold:
            first[key] = {**location, "value": value}


def official_success(checker, qpos, qvel) -> bool:
    flattened = np.concatenate(([0.0], qpos, qvel))
    checker.set_init_state(flattened)
    return bool(checker.check_success())


def mjwarp_contact_count(data) -> int | None:
    """Return the active contact count across supported MJWarp data layouts."""
    for name in ("nacon", "ncon"):
        value = getattr(data, name, None)
        if value is None:
            continue
        try:
            array = value.numpy()
            return int(np.asarray(array).reshape(-1)[0])
        except (AttributeError, IndexError, TypeError, ValueError):
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def main() -> None:
    args = parse_args()
    if (
        args.demo_id < 0
        or args.control_freq <= 0
        or args.matrix_damping < 0
        or args.model_seed < 0
    ):
        raise ValueError("invalid diagnostic arguments")
    wp.set_device(args.device)
    task, inits = task_and_inits(args.suite, args.task_id)
    cpu = make_cpu_env(task, args.control_freq, args.model_seed)
    warp_env = None
    try:
        shared_xml = cpu.sim.model.get_xml()
        model = mujoco.MjModel.from_xml_string(shared_xml)
        cpu_model = cpu.sim.model
        if (cpu_model.nq, cpu_model.nv, cpu_model.nu) != (model.nq, model.nv, model.nu):
            raise RuntimeError("CPU and MJWarp model dimensions differ")
        # Index-aligned on BOTH sides. robosuite's `model.geom_names` is a tuple
        # of the NAMED geoms only, so on any scene containing an unnamed geom it
        # is shorter than `ngeom` and can never equal an index-ordered list --
        # the check then fails on a pair of models that are in fact identical.
        # Measured on libero_10: `geom_names` 156 vs `ngeom` 162, every CPU name
        # present on the other side, and index-aligned comparison equal on all
        # of tasks 0/2/5/8/9. It passed on libero_spatial only because those
        # scenes happen to name every geom.
        #
        # 📌 So the cross-engine fidelity check (G3) was not merely un-run on
        # libero_10 -- it was structurally incapable of running there, on the
        # exact suite whose domain fine-tune regressed by 7.2pp.
        raw_cpu_model = getattr(cpu_model, "_model", cpu_model)
        for object_type, count in (
            (mujoco.mjtObj.mjOBJ_BODY, model.nbody),
            (mujoco.mjtObj.mjOBJ_GEOM, model.ngeom),
        ):
            cpu_names = names(raw_cpu_model, object_type, count)
            warp_names = names(model, object_type, count)
            if cpu_names != warp_names:
                first = next(
                    (i for i, (a, b) in enumerate(zip(cpu_names, warp_names)) if a != b),
                    None,
                )
                raise RuntimeError(
                    f"model ordering differs for object type {object_type} at "
                    f"index {first}: {cpu_names[first]!r} vs {warp_names[first]!r}"
                )

        if args.dataset:
            dataset_path = Path(args.dataset).expanduser().resolve()
        else:
            from libero.libero import get_libero_path

            dataset_path = (
                Path(get_libero_path("datasets"))
                / args.suite
                / f"{task.name}_demo.hdf5"
            )
        with h5py.File(dataset_path, "r") as handle:
            demo = handle["data"][f"demo_{args.demo_id}"]
            actions = np.asarray(demo["actions"][:], dtype=np.float32)
            states = np.asarray(demo["states"][:], dtype=np.float64)
        if args.control_steps is not None:
            if args.control_steps < 1:
                raise ValueError("--control_steps must be positive")
            actions = actions[: args.control_steps]

        initial = states[0]
        initial_qpos = initial[1 : 1 + model.nq]
        initial_qvel = initial[1 + model.nq : 1 + model.nq + model.nv]
        cpu.set_init_state(initial)
        # ControlEnv.set_init_state updates MuJoCo data but does not invalidate
        # robosuite's controller cache. The refreshed mode isolates OSC/physics;
        # official_stale reproduces the upstream reset/set_init_state protocol.
        if args.cpu_controller_cache == "refreshed":
            cpu.env.robots[0].controller.update(force=True)
        warp_env = WarpVecEnv(
            model,
            1,
            init_states=inits,
            substeps=1,
            nconmax_per_world=args.con,
            njmax_per_world=args.jac,
            use_cuda_graph=False,
            seed=0,
            mjwarp_compatibility=args.mjwarp_compatibility,
        )
        warp_env.set_state(initial_qpos.astype(np.float32), initial_qvel.astype(np.float32))
        controller = WarpTorqueOSC(warp_env, matrix_damping=args.matrix_damping)
        robosuite_reference = cpu_nullspace_reference(cpu)
        if robosuite_reference.shape != (len(controller.arm_qpos_ids),):
            raise RuntimeError(
                "CPU and MJWarp arm joint counts differ: "
                f"{robosuite_reference.shape[0]} versus "
                f"{len(controller.arm_qpos_ids)}"
            )
        controller.reset(
            nullspace_reference=(
                robosuite_reference
                if args.nullspace_reference == "cpu_robosuite"
                else None
            )
        )
        if args.initial_pose_reference == "cpu_robosuite":
            controller.set_next_pose_reference(
                cpu.env.robots[0].controller.initial_ee_pos,
                cpu.env.robots[0].controller.initial_ee_ori_mat,
            )
        substeps = max(1, round((1.0 / args.control_freq) / model.opt.timestep))
        if substeps != int(cpu.env.control_timestep / cpu.env.model_timestep):
            raise RuntimeError("CPU and MJWarp physics substep counts differ")

        import mujoco_warp as mjw

        first: dict = {}
        records = []
        global_substep = 0
        max_values = {
            "ctrl": 0.0,
            "qpos": 0.0,
            "qvel": 0.0,
            "eef_position": 0.0,
            "body_position": 0.0,
            "demo_reference_qpos": 0.0,
        }
        for control_step, action in enumerate(actions):
            action_tensor = torch.as_tensor(
                action[None], dtype=torch.float32, device=controller.torch_device
            )
            controller.begin_action(action_tensor)
            for physics_substep in range(substeps):
                cpu.sim.forward()
                cpu.env._pre_action(action, policy_step=physics_substep == 0)
                mjw.step1(warp_env._m, warp_env._d)
                warp_controls = controller.substep_controls()
                warp_env._apply_ctrl(warp_controls)

                cpu_qpos_before = np.asarray(cpu.sim.data.qpos, dtype=np.float64).copy()
                warp_qpos_before = warp_env._d.qpos.numpy()[0].astype(np.float64)
                cpu_qvel_before = np.asarray(cpu.sim.data.qvel, dtype=np.float64).copy()
                warp_qvel_before = warp_env._d.qvel.numpy()[0].astype(np.float64)
                cpu_ctrl = np.asarray(cpu.sim.data.ctrl, dtype=np.float64).copy()
                warp_ctrl = warp_env._d.ctrl.numpy()[0].astype(np.float64)
                cpu_eef = np.asarray(
                    cpu.sim.data.site_xpos[controller.eef_site_id], dtype=np.float64
                ).copy()
                warp_eef = warp_env._d.site_xpos.numpy()[0, controller.eef_site_id].astype(
                    np.float64
                )
                cpu_bodies = np.asarray(cpu.sim.data.body_xpos, dtype=np.float64).copy()
                warp_bodies = warp_env._d.xpos.numpy()[0].astype(np.float64)

                ctrl_error = float(np.max(np.abs(cpu_ctrl - warp_ctrl)))
                qpos_error = float(np.max(np.abs(cpu_qpos_before - warp_qpos_before)))
                qvel_error = float(np.max(np.abs(cpu_qvel_before - warp_qvel_before)))
                eef_error = float(np.linalg.norm(cpu_eef - warp_eef))
                body_errors = np.linalg.norm(cpu_bodies - warp_bodies, axis=1)
                body_error = float(np.max(body_errors))
                qpos_argmax = int(np.argmax(np.abs(cpu_qpos_before - warp_qpos_before)))
                body_argmax = int(np.argmax(body_errors))
                location = {
                    "global_substep": global_substep,
                    "control_step": control_step,
                    "physics_substep": physics_substep,
                }
                for metric, value in (
                    ("ctrl", ctrl_error),
                    ("qpos", qpos_error),
                    ("qvel", qvel_error),
                    ("eef_position", eef_error),
                    ("body_position", body_error),
                ):
                    max_values[metric] = max(max_values[metric], value)
                    first_crossing(first, metric, value, location)

                cpu.sim.step()
                mjw.step2(warp_env._m, warp_env._d)
                records.append(
                    {
                        **location,
                        "ctrl_max_abs": ctrl_error,
                        "qpos_max_abs": qpos_error,
                        "qvel_max_abs": qvel_error,
                        "eef_position_l2": eef_error,
                        "body_position_max_l2": body_error,
                        "qpos_argmax": qpos_argmax,
                        "qpos_argmax_name": qpos_label(model, qpos_argmax),
                        "body_argmax": body_argmax,
                        "body_argmax_name": names(
                            model, mujoco.mjtObj.mjOBJ_BODY, model.nbody
                        )[body_argmax],
                        "cpu_ncon": int(cpu.sim.data.ncon),
                        "mjwarp_ncon": mjwarp_contact_count(warp_env._d),
                    }
                )
                global_substep += 1

            reference_index = min(control_step + 1, len(states) - 1)
            reference_qpos = states[reference_index, 1 : 1 + model.nq]
            cpu_reference_error = float(
                np.max(np.abs(np.asarray(cpu.sim.data.qpos) - reference_qpos))
            )
            max_values["demo_reference_qpos"] = max(
                max_values["demo_reference_qpos"], cpu_reference_error
            )
            records[-1]["cpu_to_demo_reference_qpos_max_abs"] = cpu_reference_error

        final_cpu_qpos = np.asarray(cpu.sim.data.qpos, dtype=np.float64).copy()
        final_cpu_qvel = np.asarray(cpu.sim.data.qvel, dtype=np.float64).copy()
        final_warp_qpos = warp_env._d.qpos.numpy()[0].astype(np.float64)
        final_warp_qvel = warp_env._d.qvel.numpy()[0].astype(np.float64)
        cpu_success = bool(cpu.check_success())
        warp_success = official_success(cpu, final_warp_qpos, final_warp_qvel)
        output = {
            "format_version": 1,
            "pipeline": "paired_CPU_robosuite_OSC_vs_WarpTorqueOSC_every_physics_substep",
            "suite": args.suite,
            "task_id": args.task_id,
            "task_language": task.language,
            "demo_id": args.demo_id,
            "dataset": str(dataset_path),
            "control_steps": len(actions),
            "physics_substeps_per_control": substeps,
            "matrix_damping": args.matrix_damping,
            "mjwarp_compatibility": warp_env.mjwarp_compatibility,
            "model_source": "cpu_control_env_compiled_xml",
            "model_xml_sha256": hashlib.sha256(shared_xml.encode()).hexdigest(),
            "cpu_controller_cache": args.cpu_controller_cache,
            "cpu_controller_state_refreshed_after_set_init_state": (
                args.cpu_controller_cache == "refreshed"
            ),
            "nullspace_reference": args.nullspace_reference,
            "initial_pose_reference": args.initial_pose_reference,
            "cpu_robosuite_nullspace_qpos": robosuite_reference.tolist(),
            "eef_site_id": controller.eef_site_id,
            "eef_site_name": names(
                model, mujoco.mjtObj.mjOBJ_SITE, model.nsite
            )[controller.eef_site_id],
            "first_threshold_crossings": first,
            "max_errors": max_values,
            "final_qpos_max_abs": float(
                np.max(np.abs(final_cpu_qpos - final_warp_qpos))
            ),
            "final_qvel_max_abs": float(
                np.max(np.abs(final_cpu_qvel - final_warp_qvel))
            ),
            "cpu_official_success": cpu_success,
            "mjwarp_state_cpu_official_success": warp_success,
            "records": records,
        }
        atomic_json_dump(output, args.output)
        print(
            json.dumps(
                {
                    key: output[key]
                    for key in (
                        "task_language",
                        "demo_id",
                        "control_steps",
                        "first_threshold_crossings",
                        "max_errors",
                        "final_qpos_max_abs",
                        "final_qvel_max_abs",
                        "cpu_official_success",
                        "mjwarp_state_cpu_official_success",
                    )
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        if warp_env is not None:
            warp_env.close()
        cpu.close()


if __name__ == "__main__":
    main()
