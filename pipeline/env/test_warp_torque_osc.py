#!/usr/bin/env python3
"""Numerical gate for MJWarp torque OSC against the robosuite equations."""
from __future__ import annotations

import argparse
import os
import sys

import mujoco
import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_torque_osc import WarpTorqueOSC
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=30)
    return parser.parse_args()


def cpu_osc(model, qpos, qvel, site_id, arm_dofs, arm_qpos, action):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    body_id = int(model.site_bodyid[site_id])
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, data.site_xpos[site_id], body_id)
    jac = np.concatenate((jacp[:, arm_dofs], jacr[:, arm_dofs]), axis=0)
    mass_full = np.zeros((model.nv, model.nv))
    if hasattr(data, "qM"):  # mujoco < 3.10: legacy sparse ancestor-walk mjData.qM
        mujoco.mj_fullM(model, mass_full, data.qM)
    else:  # mujoco >= 3.10 keeps only the CSR mjData.M and takes (m, d, dst)
        mujoco.mj_fullM(model, data, mass_full)
    mass = mass_full[np.ix_(arm_dofs, arm_dofs)]

    axis_angle = action[3:6] * 0.5
    angle = np.linalg.norm(axis_angle)
    if angle < 1e-12:
        delta_rotation = np.eye(3)
    else:
        axis = axis_angle / angle
        skew = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
        )
        delta_rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    current_rotation = data.site_xmat[site_id].reshape(3, 3)
    goal_rotation = delta_rotation @ current_rotation
    orientation_error = 0.5 * sum(
        np.cross(current_rotation[:, i], goal_rotation[:, i]) for i in range(3)
    )
    pose_error = np.concatenate((action[:3] * 0.05, orientation_error))
    task_velocity = jac @ qvel[arm_dofs]
    desired = 150.0 * pose_error - 2.0 * np.sqrt(150.0) * task_velocity
    mass_inv = np.linalg.inv(mass)
    lambda_pos = np.linalg.pinv(jac[:3] @ mass_inv @ jac[:3].T)
    lambda_ori = np.linalg.pinv(jac[3:] @ mass_inv @ jac[3:].T)
    wrench = np.concatenate((lambda_pos @ desired[:3], lambda_ori @ desired[3:]))
    torque = jac.T @ wrench + data.qfrc_bias[arm_dofs]

    lambda_full = np.linalg.pinv(jac @ mass_inv @ jac.T)
    jbar = mass_inv @ jac.T @ lambda_full
    nullspace = np.eye(len(arm_dofs)) - jbar @ jac
    null_acc = 10.0 * (qpos[arm_qpos] - qpos[arm_qpos]) - 2.0 * np.sqrt(10.0) * qvel[arm_dofs]
    torque += nullspace.T @ (mass @ null_acc)
    return torque


def main():
    args = parse_args()
    wp.set_device(args.device)
    model, inits, task, _ = libero_model_and_inits(args.suite, args.task_id)
    env = WarpVecEnv(
        model,
        args.worlds,
        init_states=inits,
        substeps=1,
        nconmax_per_world=1024,
        njmax_per_world=1600,
        use_cuda_graph=False,
        seed=0,
    )
    env.reset(randomize=False)
    controller = WarpTorqueOSC(env)
    action = torch.zeros((args.worlds, 7), device=controller.torch_device)
    action[:, 0] = torch.linspace(-0.2, 0.2, args.worlds, device=action.device)
    action[:, 1] = 0.1
    action[:, 4] = -0.05
    action[:, 6] = -1.0

    reference_position, reference_rotation = controller._current_pose()
    override_position = reference_position + 1e-3
    controller.set_next_pose_reference(override_position, reference_rotation)
    controller.begin_action(torch.zeros_like(action))
    torch.testing.assert_close(controller._goal_position, override_position)
    controller.begin_action(torch.zeros_like(action))
    current_position, current_rotation = controller._current_pose()
    torch.testing.assert_close(controller._goal_position, current_position)
    torch.testing.assert_close(controller._goal_rotation, current_rotation)

    selected = torch.tensor([0, args.worlds - 1], device=action.device)
    selected_position = current_position.index_select(0, selected) + 2e-3
    selected_rotation = current_rotation.index_select(0, selected)
    controller.set_next_pose_reference(
        selected_position, selected_rotation, indices=selected
    )
    controller.begin_action(torch.zeros_like(action))
    expected_position = current_position.clone()
    expected_position.index_copy_(0, selected, selected_position)
    torch.testing.assert_close(controller._goal_position, expected_position)

    import mujoco_warp as mjw

    mjw.step1(env._m, env._d)
    controller.begin_action(action)
    controls = controller.substep_controls()
    if not torch.isfinite(controls).all():
        raise AssertionError("torque OSC produced non-finite controls")
    qpos = env._d.qpos.numpy()
    qvel = env._d.qvel.numpy()
    controls_host = controls.detach().cpu().numpy()
    cpu_controls = []
    for world_id in range(args.worlds):
        cpu_controls.append(
            cpu_osc(
                model,
                qpos[world_id],
                qvel[world_id],
                controller.eef_site_id,
                np.asarray(controller.arm_dof_ids),
                np.asarray(controller.arm_qpos_ids),
                action[world_id].detach().cpu().numpy(),
            )
        )
    cpu_controls = np.asarray(cpu_controls)
    warp_arm = controls_host[:, controller.arm_actuator_ids]
    arm_limits = model.actuator_ctrlrange[np.asarray(controller.arm_actuator_ids)]
    cpu_controls = np.clip(cpu_controls, arm_limits[:, 0], arm_limits[:, 1])
    max_error = float(np.max(np.abs(warp_arm - cpu_controls)))
    if max_error > 3e-3:
        raise AssertionError(f"CPU/MJWarp torque OSC mismatch: {max_error:.3e}")

    gripper = controls_host[:, controller.gripper_actuator_ids]
    expected_gripper = np.broadcast_to(
        (
            controller._gripper_bias
            - controller.gripper_action_step
            * controller._gripper_weight
            * controller._gripper_close_direction
        ).cpu().numpy(),
        gripper.shape,
    )
    np.testing.assert_allclose(gripper, expected_gripper, atol=1e-6)
    for step in range(args.steps):
        test_action = action.clone()
        test_action[:, 0] = 0.15 * np.sin(step * 0.2)
        test_action[:, 1] = 0.1 * np.cos(step * 0.17)
        test_action[:, 5] = 0.05 * np.sin(step * 0.11)
        test_action[:, 6] = -1.0 if step < args.steps // 2 else 1.0
        env.step_with_split_controller(test_action, controller, return_obs=False)
        state = env.observe(to_host=True)
        if not np.isfinite(state["qpos"]).all() or not np.isfinite(state["qvel"]).all():
            raise AssertionError(f"non-finite state at control step {step}")

    print(f"task: {task.language}")
    print(f"CPU-vs-MJWarp OSC torque max error: {max_error:.3e}")
    print(
        f"device={controller.torch_device} worlds={args.worlds} "
        f"arm_actuators={controller.arm_actuator_ids} "
        f"gripper_actuators={controller.gripper_actuator_ids}"
    )
    print(f"original torque motors + gripper servos PASS; {args.steps}-step finite rollout PASS")
    env.close()


if __name__ == "__main__":
    main()
