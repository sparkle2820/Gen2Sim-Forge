#!/usr/bin/env python3
"""Numerical and action-semantics smoke tests for WarpOSCAdapter."""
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
from warp_osc_adapter import WarpOSCAdapter
from warp_position_control import make_position_actuators
from warp_vec_env import WarpVecEnv


_MJCF = r"""
<mujoco model="osc_adapter_test">
  <option timestep="0.002" gravity="0 0 0"/>
  <default>
    <joint damping="2" armature="0.1" limited="true"/>
    <geom density="100" contype="0" conaffinity="0"/>
    <position kp="20" kv="4"/>
  </default>
  <worldbody>
    <body name="link1" pos="0 0 0.2">
      <joint name="shoulder" type="hinge" axis="0 0 1" range="-170 170"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.025"/>
      <body name="link2" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 0 1" range="-170 170"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.02"/>
        <body name="eef" pos="0.4 0 0">
          <site name="test_grip_site" size="0.01"/>
          <body name="left_finger" pos="0 0 0">
            <joint name="left_finger_joint" type="slide" axis="0 1 0" range="0 0.04"/>
            <geom type="box" pos="0 0.03 0" size="0.02 0.01 0.01"/>
          </body>
          <body name="right_finger" pos="0 0 0">
            <joint name="right_finger_joint" type="slide" axis="0 -1 0" range="0 0.04"/>
            <geom type="box" pos="0 -0.03 0" size="0.02 0.01 0.01"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder" ctrlrange="-10 10"/>
    <motor name="elbow_motor" joint="elbow" ctrlrange="-10 10"/>
    <position name="left_gripper_pos" joint="left_finger_joint" ctrlrange="0 0.04"/>
    <position name="right_gripper_pos" joint="right_finger_joint" ctrlrange="0 0.04"/>
  </actuator>
</mujoco>
"""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--worlds", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    wp.set_device(args.device)
    mjm = mujoco.MjModel.from_xml_string(_MJCF)
    gripper_gain = mjm.actuator_gainprm[2:, :3].copy()
    gripper_bias = mjm.actuator_biasprm[2:, :3].copy()
    make_position_actuators(mjm, kp=25.0, kv=5.0)
    np.testing.assert_allclose(mjm.actuator_gainprm[:2, 0], 25.0)
    np.testing.assert_allclose(
        mjm.actuator_biasprm[:2, 1:3], np.tile([-25.0, -5.0], (2, 1))
    )
    np.testing.assert_allclose(mjm.actuator_gainprm[2:, :3], gripper_gain)
    np.testing.assert_allclose(mjm.actuator_biasprm[2:, :3], gripper_bias)
    qpos = np.zeros((args.worlds, mjm.nq), dtype=np.float32)
    qpos[:, 0] = np.linspace(-0.7, -0.2, args.worlds)
    qpos[:, 1] = np.linspace(0.5, 1.0, args.worlds)
    qpos[:, 2:] = 0.04

    env = WarpVecEnv(
        mjm,
        args.worlds,
        substeps=5,
        nconmax_per_world=8,
        njmax_per_world=16,
        use_cuda_graph=True,
        seed=0,
    )
    env.set_state(qpos)
    adapter = WarpOSCAdapter(
        env,
        eef_site="test_grip_site",
        arm_joints=("shoulder", "elbow"),
        gripper_joints=("left_finger_joint", "right_finger_joint"),
        damping=0.02,
    )

    warp_jac = adapter.jacobian().detach().cpu().numpy()
    cpu_jac = np.zeros_like(warp_jac)
    site_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "test_grip_site")
    body_id = int(mjm.site_bodyid[site_id])
    arm_dofs = np.asarray(adapter.arm_dof_ids)
    for world_id in range(args.worlds):
        data = mujoco.MjData(mjm)
        data.qpos[:] = qpos[world_id]
        mujoco.mj_forward(mjm, data)
        jacp = np.zeros((3, mjm.nv))
        jacr = np.zeros((3, mjm.nv))
        mujoco.mj_jac(
            mjm, data, jacp, jacr, data.site_xpos[site_id], body_id
        )
        cpu_jac[world_id] = np.concatenate(
            (jacp[:, arm_dofs], jacr[:, arm_dofs]), axis=0
        )
    jac_error = float(np.max(np.abs(warp_jac - cpu_jac)))
    if jac_error > 2e-5:
        raise AssertionError(f"CPU/MJWarp Jacobian mismatch: {jac_error:.3e}")

    neutral = torch.zeros((args.worlds, 7), device=adapter.torch_device)
    neutral[:, 6] = -1.0
    neutral_targets = adapter(neutral)
    np.testing.assert_allclose(
        neutral_targets[:, :2].detach().cpu().numpy(), qpos[:, :2], atol=1e-6
    )
    np.testing.assert_allclose(
        neutral_targets[:, 2:].detach().cpu().numpy(), 0.04, atol=1e-6
    )

    close_action = neutral.clone()
    close_action[:, 6] = 1.0
    close_targets = adapter(close_action)
    np.testing.assert_allclose(
        close_targets[:, 2:].detach().cpu().numpy(), 0.0, atol=1e-6
    )

    move_x = neutral.clone()
    move_x[:, 0] = 1.0
    move_targets = adapter(move_x)
    dq = (move_targets[:, :2] - neutral_targets[:, :2]).detach().cpu().numpy()
    achieved = np.einsum("wij,wj->wi", warp_jac, dq)
    if not np.all(achieved[:, 0] > 0):
        raise AssertionError(f"positive x action moved the wrong way: {achieved[:, 0]}")

    for step in range(50):
        actions = torch.zeros((args.worlds, 7), device=adapter.torch_device)
        actions[:, 0] = 0.2 * np.sin(step * 0.1)
        actions[:, 1] = 0.2 * np.cos(step * 0.1)
        actions[:, 5] = 0.1 * np.sin(step * 0.07)
        actions[:, 6] = -1.0 if step < 25 else 1.0
        targets = adapter(actions)
        if not torch.isfinite(targets).all():
            raise AssertionError(f"adapter produced non-finite targets at step {step}")
        env.step(targets, return_obs=False)
        state = env.observe(to_host=True)
        if not np.isfinite(state["qpos"]).all() or not np.isfinite(state["qvel"]).all():
            raise AssertionError(
                f"MJWarp physics produced a non-finite state at step {step}; "
                f"target_absmax={targets.abs().max().item():.3g}"
            )

    print(f"CPU-vs-MJWarp jacobian max error: {jac_error:.3e}")
    print(
        "servo preservation PASS; action semantics: neutral/open PASS, "
        "close PASS, positive-x PASS, "
        "50-step finite rollout PASS"
    )
    print(
        f"device={adapter.torch_device} worlds={args.worlds} "
        f"arm_joints={adapter.arm_joint_ids} gripper_joints={adapter.gripper_joint_ids}"
    )
    env.close()


if __name__ == "__main__":
    main()

