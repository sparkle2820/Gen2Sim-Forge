#!/usr/bin/env python3
"""Batched LIBERO OSC actions to MJWarp joint-position targets.

LIBERO policies emit normalized 7D actions: delta position, delta axis-angle,
and gripper command.  ``WarpOSCAdapter`` converts those actions for every
MJWarp world with the public ``mujoco_warp.jac`` API and a damped least-squares
IK solve.  No CPU MuJoCo step or per-world robosuite controller is used.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from warp_libero_reward import _resolve_manipulator_parts


@wp.kernel
def _gather_point(
    positions: wp.array2d(dtype=wp.vec3),
    point_id: int,
    points: wp.array(dtype=wp.vec3),
):
    world_id = wp.tid()
    points[world_id] = positions[world_id, point_id]


def _names_to_ids(mjm, obj_type, names, label):
    ids = []
    for name in names:
        obj_id = mujoco.mj_name2id(mjm, obj_type, name)
        if obj_id < 0:
            raise KeyError(f"{label} {name!r} not found in compiled model")
        ids.append(int(obj_id))
    return ids


def _auto_eef_site(mjm):
    candidates = []
    for site_id in range(mjm.nsite):
        name = (
            mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_SITE, site_id) or ""
        ).lower()
        if name.endswith("grip_site") or name.endswith("eef_site"):
            candidates.append(site_id)
    return candidates[0] if len(candidates) == 1 else None


def _is_ancestor_body(mjm, ancestor, body):
    while body > 0:
        if body == ancestor:
            return True
        body = int(mjm.body_parentid[body])
    return ancestor == 0 and body == 0


def _axis_angle_to_matrix(axis_angle):
    theta = torch.linalg.vector_norm(axis_angle, dim=1, keepdim=True)
    axis = axis_angle / torch.clamp(theta, min=1e-8)
    x, y, z = axis.unbind(dim=1)
    zero = torch.zeros_like(x)
    skew = torch.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero), dim=1
    ).reshape(-1, 3, 3)
    identity = torch.eye(
        3, dtype=axis_angle.dtype, device=axis_angle.device
    ).expand(axis_angle.shape[0], -1, -1)
    sin_theta = torch.sin(theta)[:, :, None]
    cos_theta = torch.cos(theta)[:, :, None]
    rotation = identity + sin_theta * skew + (1.0 - cos_theta) * (skew @ skew)
    small = (theta[:, 0] < 1e-7)[:, None, None]
    return torch.where(small, identity, rotation)


def _orientation_error(desired, current):
    return 0.5 * (
        torch.linalg.cross(current[:, :, 0], desired[:, :, 0], dim=1)
        + torch.linalg.cross(current[:, :, 1], desired[:, :, 1], dim=1)
        + torch.linalg.cross(current[:, :, 2], desired[:, :, 2], dim=1)
    )


class WarpOSCAdapter:
    """Map batched normalized OSC actions to batched position controls.

    The default action scaling matches robosuite's ``osc_pose.json``:
    ``0.05 m`` translation and ``0.5 rad`` axis-angle per action dimension.
    The arm and two-finger gripper are discovered from the compiled model;
    names can be supplied explicitly for other robot naming conventions.
    """

    def __init__(
        self,
        env,
        *,
        eef_site: Optional[str] = None,
        eef_body: Optional[str] = None,
        arm_joints: Optional[Sequence[str]] = None,
        gripper_joints: Optional[Sequence[str]] = None,
        position_scale: float = 0.05,
        rotation_scale: float = 0.5,
        rotation_weight: float = 1.0,
        damping: float = 0.05,
        max_joint_delta: float = 0.2,
        compensate_bias_force: bool = True,
        gripper_open_targets: Optional[Sequence[float]] = None,
        gripper_closed_targets: Optional[Sequence[float]] = None,
    ):
        if not hasattr(mjw, "jac"):
            raise RuntimeError(
                "mujoco-warp does not expose mjw.jac; install "
                "mujoco-warp>=3.10.0.2,<4"
            )
        if eef_site is not None and eef_body is not None:
            raise ValueError("pass at most one of eef_site and eef_body")
        if position_scale <= 0 or rotation_scale <= 0:
            raise ValueError("OSC action scales must be positive")
        if rotation_weight <= 0 or damping <= 0 or max_joint_delta <= 0:
            raise ValueError("rotation_weight, damping, and max_joint_delta must be positive")

        self.env = env
        self.mjm = env.mjm
        self._m = env._m
        self._d = env._d
        self.num_worlds = env.N
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        self.rotation_weight = float(rotation_weight)
        self.damping = float(damping)
        self.max_joint_delta = float(max_joint_delta)
        self.compensate_bias_force = bool(compensate_bias_force)

        explicit_gripper_names = (
            tuple(gripper_joints) if gripper_joints is not None else None
        )
        resolved_eef, _, resolved_gripper = _resolve_manipulator_parts(
            self.mjm, eef_body, None, explicit_gripper_names
        )
        self.gripper_joint_ids = tuple(int(jid) for jid in resolved_gripper)

        if eef_site is not None:
            self.eef_site_id = _names_to_ids(
                self.mjm, mujoco.mjtObj.mjOBJ_SITE, [eef_site], "end-effector site"
            )[0]
            self.eef_body_id = int(self.mjm.site_bodyid[self.eef_site_id])
        elif eef_body is not None:
            self.eef_site_id = None
            self.eef_body_id = int(resolved_eef)
        else:
            self.eef_site_id = _auto_eef_site(self.mjm)
            self.eef_body_id = (
                int(self.mjm.site_bodyid[self.eef_site_id])
                if self.eef_site_id is not None
                else int(resolved_eef)
            )

        if arm_joints is None:
            arm_joint_ids = []
            for actuator_id in range(self.mjm.nu):
                joint_id = int(self.mjm.actuator_trnid[actuator_id, 0])
                if joint_id < 0 or joint_id in self.gripper_joint_ids:
                    continue
                joint_type = int(self.mjm.jnt_type[joint_id])
                joint_body = int(self.mjm.jnt_bodyid[joint_id])
                if (
                    joint_type in (
                        int(mujoco.mjtJoint.mjJNT_HINGE),
                        int(mujoco.mjtJoint.mjJNT_SLIDE),
                    )
                    and _is_ancestor_body(self.mjm, joint_body, self.eef_body_id)
                ):
                    arm_joint_ids.append(joint_id)
        else:
            arm_joint_ids = _names_to_ids(
                self.mjm, mujoco.mjtObj.mjOBJ_JOINT, arm_joints, "arm joint"
            )
        if not arm_joint_ids:
            raise ValueError(
                "no actuated one-DoF arm joints affect the end effector; "
                "pass arm_joints explicitly"
            )
        if len(set(arm_joint_ids)) != len(arm_joint_ids):
            raise ValueError("arm_joints contains duplicates")
        self.arm_joint_ids = tuple(arm_joint_ids)

        actuator_by_joint = {}
        actuator_qpos = []
        actuator_dof = []
        for actuator_id in range(self.mjm.nu):
            joint_id = int(self.mjm.actuator_trnid[actuator_id, 0])
            if joint_id < 0:
                raise ValueError(
                    "WarpOSCAdapter requires every actuator to use a joint transmission; "
                    f"actuator {actuator_id} does not"
                )
            joint_type = int(self.mjm.jnt_type[joint_id])
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise ValueError(
                    "WarpOSCAdapter requires scalar hinge/slide actuator targets; "
                    f"actuator {actuator_id} targets joint {joint_id} type {joint_type}"
                )
            if joint_id in actuator_by_joint:
                raise ValueError(f"multiple actuators target joint {joint_id}")
            actuator_by_joint[joint_id] = actuator_id
            actuator_qpos.append(int(self.mjm.jnt_qposadr[joint_id]))
            actuator_dof.append(int(self.mjm.jnt_dofadr[joint_id]))

        missing = [jid for jid in self.arm_joint_ids + self.gripper_joint_ids if jid not in actuator_by_joint]
        if missing:
            raise ValueError(f"resolved joints have no actuator: {missing}")
        self.arm_actuator_ids = tuple(actuator_by_joint[jid] for jid in self.arm_joint_ids)
        self.arm_dof_ids = tuple(actuator_dof[aid] for aid in self.arm_actuator_ids)
        self.gripper_actuator_ids = tuple(
            actuator_by_joint[jid] for jid in self.gripper_joint_ids
        )

        device = self._d.qpos.device
        self._points = wp.empty(self.num_worlds, dtype=wp.vec3, device=device)
        self._body_ids = wp.full(
            self.num_worlds, self.eef_body_id, dtype=wp.int32, device=device
        )
        self._jacp = wp.empty(
            (self.num_worlds, 3, self.mjm.nv), dtype=float, device=device
        )
        self._jacr = wp.empty(
            (self.num_worlds, 3, self.mjm.nv), dtype=float, device=device
        )
        self._qpos = wp.to_torch(self._d.qpos)
        self._qfrc_bias = wp.to_torch(self._d.qfrc_bias)
        self._actuator_qpos_ids = torch.as_tensor(
            actuator_qpos, dtype=torch.long, device=self._qpos.device
        )
        self._arm_actuator_ids = torch.as_tensor(
            self.arm_actuator_ids, dtype=torch.long, device=self._qpos.device
        )
        self._arm_dof_ids = torch.as_tensor(
            self.arm_dof_ids, dtype=torch.long, device=self._qpos.device
        )
        self._gripper_actuator_ids = torch.as_tensor(
            self.gripper_actuator_ids, dtype=torch.long, device=self._qpos.device
        )
        arm_kp = np.asarray(
            [self.mjm.actuator_gainprm[aid, 0] for aid in self.arm_actuator_ids],
            dtype=np.float32,
        )
        if self.compensate_bias_force and np.any(arm_kp <= 0):
            raise ValueError(
                "bias-force compensation requires positive position-actuator kp; "
                f"resolved gains are {arm_kp.tolist()}"
            )
        self._arm_kp = torch.as_tensor(arm_kp, device=self._qpos.device)

        lower = np.full(self.mjm.nu, -np.inf, dtype=np.float32)
        upper = np.full(self.mjm.nu, np.inf, dtype=np.float32)
        for actuator_id, qpos_id in enumerate(actuator_qpos):
            joint_id = int(self.mjm.actuator_trnid[actuator_id, 0])
            if self.mjm.jnt_limited[joint_id]:
                lower[actuator_id], upper[actuator_id] = self.mjm.jnt_range[joint_id]
        self._target_lower = torch.as_tensor(lower, device=self._qpos.device)
        self._target_upper = torch.as_tensor(upper, device=self._qpos.device)

        if (gripper_open_targets is None) != (gripper_closed_targets is None):
            raise ValueError(
                "gripper_open_targets and gripper_closed_targets must be passed together"
            )
        if gripper_open_targets is None:
            open_targets, closed_targets = [], []
            for joint_id in self.gripper_joint_ids:
                lo, hi = (float(x) for x in self.mjm.jnt_range[joint_id])
                closed = lo if abs(lo) <= abs(hi) else hi
                opened = hi if closed == lo else lo
                open_targets.append(opened)
                closed_targets.append(closed)
        else:
            if len(gripper_open_targets) != 2 or len(gripper_closed_targets) != 2:
                raise ValueError("two-finger gripper targets must each contain two values")
            open_targets = [float(x) for x in gripper_open_targets]
            closed_targets = [float(x) for x in gripper_closed_targets]
        self._gripper_open = torch.as_tensor(
            open_targets, dtype=torch.float32, device=self._qpos.device
        )
        self._gripper_closed = torch.as_tensor(
            closed_targets, dtype=torch.float32, device=self._qpos.device
        )

        self._identity6 = torch.eye(6, dtype=torch.float32, device=self._qpos.device)
        self._row_weights = torch.tensor(
            [1.0, 1.0, 1.0, rotation_weight, rotation_weight, rotation_weight],
            dtype=torch.float32,
            device=self._qpos.device,
        )
        self._goal_position = None
        self._goal_rotation = None
        self._goal_gripper = None

    @property
    def torch_device(self):
        return self._qpos.device

    def jacobian(self):
        """Return the current batched 6D arm Jacobian as a torch tensor."""
        positions = (
            self._d.site_xpos if self.eef_site_id is not None else self._d.xpos
        )
        point_id = self.eef_site_id if self.eef_site_id is not None else self.eef_body_id
        wp.launch(
            _gather_point,
            dim=self.num_worlds,
            inputs=[positions, point_id],
            outputs=[self._points],
            device=self._points.device,
        )
        mjw.jac(
            self._m, self._d, self._jacp, self._jacr, self._points, self._body_ids
        )
        jacp = wp.to_torch(self._jacp).index_select(2, self._arm_dof_ids)
        jacr = wp.to_torch(self._jacr).index_select(2, self._arm_dof_ids)
        return torch.cat((jacp, jacr), dim=1)

    def _current_pose(self):
        if self.eef_site_id is not None:
            positions = wp.to_torch(self._d.site_xpos)
            rotations = wp.to_torch(self._d.site_xmat)
            point_id = self.eef_site_id
        else:
            positions = wp.to_torch(self._d.xpos)
            rotations = wp.to_torch(self._d.xmat)
            point_id = self.eef_body_id
        position = positions[:, point_id]
        rotation = rotations[:, point_id]
        if rotation.shape[-2:] != (3, 3):
            rotation = rotation.reshape(self.num_worlds, 3, 3)
        return position, rotation

    def _normalize_actions(self, actions):
        action = torch.as_tensor(actions, dtype=torch.float32, device=self._qpos.device)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.shape == (1, 7) and self.num_worlds != 1:
            action = action.expand(self.num_worlds, -1)
        if action.shape != (self.num_worlds, 7):
            raise ValueError(
                f"actions must have shape ({self.num_worlds}, 7), got {tuple(action.shape)}"
            )
        return action.clamp(-1.0, 1.0)

    def _desired_to_targets(self, desired, gripper_action):
        jac = self.jacobian()
        weighted_jac = jac * self._row_weights[None, :, None]
        weighted_desired = desired * self._row_weights[None, :]
        system = weighted_jac @ weighted_jac.transpose(1, 2)
        system = system + (self.damping * self.damping) * self._identity6[None]
        solved = torch.linalg.solve(system, weighted_desired.unsqueeze(-1))
        joint_delta = (weighted_jac.transpose(1, 2) @ solved).squeeze(-1)
        joint_delta = joint_delta.clamp(-self.max_joint_delta, self.max_joint_delta)

        targets = self._qpos.index_select(1, self._actuator_qpos_ids).clone()
        targets[:, self._arm_actuator_ids] += joint_delta
        if self.compensate_bias_force:
            bias_force = self._qfrc_bias.index_select(1, self._arm_dof_ids)
            targets[:, self._arm_actuator_ids] += bias_force / self._arm_kp[None]
        closed_fraction = 0.5 * (gripper_action[:, None] + 1.0)
        gripper_targets = (
            self._gripper_open[None] * (1.0 - closed_fraction)
            + self._gripper_closed[None] * closed_fraction
        )
        targets[:, self._gripper_actuator_ids] = gripper_targets
        return torch.maximum(
            torch.minimum(targets, self._target_upper[None]), self._target_lower[None]
        )

    def action_to_targets(self, actions):
        """Convert ``(nworld, 7)`` normalized actions to ``(nworld, nu)`` targets."""
        action = self._normalize_actions(actions)
        desired = torch.cat(
            (
                action[:, :3] * self.position_scale,
                action[:, 3:6] * self.rotation_scale,
            ),
            dim=1,
        )
        return self._desired_to_targets(desired, action[:, 6])

    def begin_action(self, actions):
        """Latch a 7D action as a task-space goal for closed-loop substeps."""
        action = self._normalize_actions(actions)
        position, rotation = self._current_pose()
        self._goal_position = position + action[:, :3] * self.position_scale
        delta_rotation = _axis_angle_to_matrix(action[:, 3:6] * self.rotation_scale)
        self._goal_rotation = delta_rotation @ rotation
        self._goal_gripper = action[:, 6].clone()

    def substep_targets(self):
        """Recompute joint targets for the latched goal at the current MJWarp state."""
        if self._goal_position is None:
            raise RuntimeError("call begin_action(actions) before substep_targets()")
        position, rotation = self._current_pose()
        desired = torch.cat(
            (
                self._goal_position - position,
                _orientation_error(self._goal_rotation, rotation),
            ),
            dim=1,
        )
        return self._desired_to_targets(desired, self._goal_gripper)

    __call__ = action_to_targets
