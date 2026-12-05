#!/usr/bin/env python3
"""Batched LIBERO-style operational-space torque control on MJWarp.

The controller keeps the compiled model's arm torque motors and gripper position
servos intact. A normalized 7D LIBERO action latches an end-effector pose goal;
every MJWarp substep recomputes Jacobians, operational-space inertia, damping,
bias compensation, and nullspace torque entirely on the selected CUDA device.
No CPU MuJoCo step or per-world robosuite controller participates in rollout.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from warp_libero_reward import _resolve_manipulator_parts
from osc_mass_solve import solve_mass_system
from warp_osc_adapter import (
    _auto_eef_site,
    _gather_point,
    _is_ancestor_body,
    _names_to_ids,
)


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
    rotation = (
        identity
        + torch.sin(theta)[:, :, None] * skew
        + (1.0 - torch.cos(theta))[:, :, None] * (skew @ skew)
    )
    return torch.where((theta[:, 0] < 1e-7)[:, None, None], identity, rotation)


def _orientation_error(desired, current):
    return 0.5 * (
        torch.linalg.cross(current[:, :, 0], desired[:, :, 0], dim=1)
        + torch.linalg.cross(current[:, :, 1], desired[:, :, 1], dim=1)
        + torch.linalg.cross(current[:, :, 2], desired[:, :, 2], dim=1)
    )


class WarpTorqueOSC:
    """Map batched normalized OSC actions to raw arm torques + gripper targets."""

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
        kp: float = 150.0,
        damping_ratio: float = 1.0,
        nullspace_kp: float = 10.0,
        matrix_damping: float = 0.0,
        uncouple_pos_ori: bool = True,
        gripper_action_step: float = 0.01,
        gripper_open_targets: Optional[Sequence[float]] = None,
        gripper_closed_targets: Optional[Sequence[float]] = None,
        diagnostic_context: str = "",
    ):
        if not all(hasattr(mjw, name) for name in ("jac", "mul_m")):
            raise RuntimeError("WarpTorqueOSC requires mujoco-warp>=3.10.0.2,<4")
        if eef_site is not None and eef_body is not None:
            raise ValueError("pass at most one of eef_site and eef_body")
        if min(position_scale, rotation_scale, kp, damping_ratio) <= 0:
            raise ValueError("action scales, kp, and damping_ratio must be positive")
        if nullspace_kp < 0 or matrix_damping < 0 or gripper_action_step <= 0:
            raise ValueError(
                "nullspace_kp and matrix_damping must be nonnegative; "
                "gripper_action_step must be positive"
            )

        self.env = env
        self.mjm = env.mjm
        self._m = env._m
        self._d = env._d
        self.num_worlds = env.N
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        self.kp = float(kp)
        self.kd = 2.0 * np.sqrt(self.kp) * float(damping_ratio)
        self.nullspace_kp = float(nullspace_kp)
        self.nullspace_kd = 2.0 * np.sqrt(self.nullspace_kp)
        self.matrix_damping = float(matrix_damping)
        self.uncouple_pos_ori = bool(uncouple_pos_ori)
        self.gripper_action_step = float(gripper_action_step)
        self.diagnostic_context = str(diagnostic_context)
        self._force_public_mass_matrix = False
        self._mass_fallback_reported = False
        self._last_normalized_action = None
        self._action_substep = 0

        explicit_gripper = tuple(gripper_joints) if gripper_joints is not None else None
        resolved_eef, _, resolved_gripper = _resolve_manipulator_parts(
            self.mjm, eef_body, None, explicit_gripper
        )
        self.gripper_joint_ids = tuple(int(x) for x in resolved_gripper)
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

        actuator_by_joint = {}
        for actuator_id in range(self.mjm.nu):
            joint_id = int(self.mjm.actuator_trnid[actuator_id, 0])
            if joint_id < 0:
                raise ValueError(
                    "WarpTorqueOSC requires joint-transmission actuators; "
                    f"actuator {actuator_id} has trnid={joint_id}"
                )
            actuator_by_joint[joint_id] = actuator_id

        if arm_joints is None:
            arm_joint_ids = []
            for actuator_id in range(self.mjm.nu):
                joint_id = int(self.mjm.actuator_trnid[actuator_id, 0])
                if joint_id in self.gripper_joint_ids:
                    continue
                joint_type = int(self.mjm.jnt_type[joint_id])
                joint_body = int(self.mjm.jnt_bodyid[joint_id])
                if (
                    joint_type
                    in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                    and _is_ancestor_body(self.mjm, joint_body, self.eef_body_id)
                ):
                    arm_joint_ids.append(joint_id)
        else:
            arm_joint_ids = _names_to_ids(
                self.mjm, mujoco.mjtObj.mjOBJ_JOINT, arm_joints, "arm joint"
            )
        if not arm_joint_ids or len(set(arm_joint_ids)) != len(arm_joint_ids):
            raise ValueError("arm_joints must resolve to unique actuated scalar joints")
        self.arm_joint_ids = tuple(int(x) for x in arm_joint_ids)
        missing = [
            jid
            for jid in self.arm_joint_ids + self.gripper_joint_ids
            if jid not in actuator_by_joint
        ]
        if missing:
            raise ValueError(f"resolved joints have no actuator: {missing}")
        self.arm_actuator_ids = tuple(actuator_by_joint[j] for j in self.arm_joint_ids)
        self.gripper_actuator_ids = tuple(
            actuator_by_joint[j] for j in self.gripper_joint_ids
        )
        self.arm_dof_ids = tuple(int(self.mjm.jnt_dofadr[j]) for j in self.arm_joint_ids)
        self.arm_qpos_ids = tuple(int(self.mjm.jnt_qposadr[j]) for j in self.arm_joint_ids)

        # Refuse position-converted arm models: this controller's output is torque.
        affine = int(mujoco.mjtBias.mjBIAS_AFFINE)
        converted = [
            aid
            for aid in self.arm_actuator_ids
            if int(self.mjm.actuator_biastype[aid]) == affine
            and abs(float(self.mjm.actuator_biasprm[aid, 1])) > 0
        ]
        if converted:
            raise ValueError(
                "WarpTorqueOSC requires the original arm torque motors; "
                f"position-like arm actuators found at ids {converted}"
            )

        device = self._d.qpos.device
        self._qpos = wp.to_torch(self._d.qpos)
        self._qvel = wp.to_torch(self._d.qvel)
        self._qfrc_bias = wp.to_torch(self._d.qfrc_bias)
        self._arm_dofs = torch.as_tensor(self.arm_dof_ids, device=self._qpos.device)
        self._arm_qpos = torch.as_tensor(self.arm_qpos_ids, device=self._qpos.device)
        self._arm_actuators = torch.as_tensor(
            self.arm_actuator_ids, device=self._qpos.device
        )
        self._gripper_actuators = torch.as_tensor(
            self.gripper_actuator_ids, device=self._qpos.device
        )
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
        self._mul_rhs = wp.zeros(
            (self.num_worlds, self.mjm.nv), dtype=float, device=device
        )
        self._mul_out = wp.zeros(
            (self.num_worlds, self.mjm.nv), dtype=float, device=device
        )
        self._mul_rhs_t = wp.to_torch(self._mul_rhs)
        self._mul_out_t = wp.to_torch(self._mul_out)
        self._mass_matrix = wp.to_torch(self._d.M)
        mass_addresses = []
        for row_dof in self.arm_dof_ids:
            for col_dof in self.arm_dof_ids:
                address = -1
                for sparse_row, sparse_col in (
                    (row_dof, col_dof),
                    (col_dof, row_dof),
                ):
                    row_start = int(self.mjm.M_rowadr[sparse_row])
                    row_count = int(self.mjm.M_rownnz[sparse_row])
                    for offset in range(row_count):
                        candidate = row_start + offset
                        if int(self.mjm.M_colind[candidate]) == sparse_col:
                            address = candidate
                            break
                    if address >= 0:
                        break
                mass_addresses.append(address)
        self._arm_mass_addresses = torch.as_tensor(
            mass_addresses, dtype=torch.long, device=self._qpos.device
        )
        self._arm_mass_valid = self._arm_mass_addresses >= 0
        self._arm_mass_all_valid = bool(self._arm_mass_valid.all())
        self._arm_mass_gather_supported = bool(
            self._mass_matrix.ndim == 2
            and self._mass_matrix.shape[0] == self.num_worlds
            and self._arm_mass_valid.any()
        )
        self._arm_mass_safe_addresses = self._arm_mass_addresses.clamp_min(0)

        ctrl_lower = self.mjm.actuator_ctrlrange[:, 0].astype(np.float32).copy()
        ctrl_upper = self.mjm.actuator_ctrlrange[:, 1].astype(np.float32).copy()
        unlimited = ~self.mjm.actuator_ctrllimited.astype(bool)
        ctrl_lower[unlimited] = -np.inf
        ctrl_upper[unlimited] = np.inf
        self._ctrl_lower = torch.as_tensor(ctrl_lower, device=self._qpos.device)
        self._ctrl_upper = torch.as_tensor(ctrl_upper, device=self._qpos.device)

        if (gripper_open_targets is None) != (gripper_closed_targets is None):
            raise ValueError("gripper open/closed targets must be supplied together")
        if gripper_open_targets is None:
            opened, closed = [], []
            for joint_id in self.gripper_joint_ids:
                lo, hi = (float(v) for v in self.mjm.jnt_range[joint_id])
                closed_value = lo if abs(lo) <= abs(hi) else hi
                opened.append(hi if closed_value == lo else lo)
                closed.append(closed_value)
        else:
            opened = [float(v) for v in gripper_open_targets]
            closed = [float(v) for v in gripper_closed_targets]
        if len(opened) != len(self.gripper_joint_ids):
            raise ValueError("gripper targets must match the resolved gripper joints")
        self._gripper_open = torch.as_tensor(opened, device=self._qpos.device)
        self._gripper_closed = torch.as_tensor(closed, device=self._qpos.device)
        gripper_ranges = self.mjm.actuator_ctrlrange[
            np.asarray(self.gripper_actuator_ids)
        ].astype(np.float32)
        gripper_bias = 0.5 * (gripper_ranges[:, 0] + gripper_ranges[:, 1])
        gripper_weight = 0.5 * (gripper_ranges[:, 1] - gripper_ranges[:, 0])
        if np.any(gripper_weight <= 0):
            raise ValueError("gripper actuators require finite increasing ctrl ranges")
        closed_normalized = (np.asarray(closed, dtype=np.float32) - gripper_bias) / gripper_weight
        self._gripper_bias = torch.as_tensor(gripper_bias, device=self._qpos.device)
        self._gripper_weight = torch.as_tensor(gripper_weight, device=self._qpos.device)
        self._gripper_close_direction = torch.as_tensor(
            np.sign(closed_normalized), device=self._qpos.device
        )
        self._gripper_command = torch.zeros(
            (self.num_worlds, len(self.gripper_actuator_ids)),
            dtype=torch.float32,
            device=self._qpos.device,
        )

        self._eye3 = torch.eye(3, device=self._qpos.device)
        self._eye6 = torch.eye(6, device=self._qpos.device)
        self._eye_arm = torch.eye(len(self.arm_dof_ids), device=self._qpos.device)
        self._goal_position = None
        self._goal_rotation = None
        self._goal_gripper = None
        self._next_reference_position = None
        self._next_reference_rotation = None
        self._initial_arm_qpos = self._qpos.index_select(1, self._arm_qpos).clone()

    @property
    def torch_device(self):
        return self._qpos.device

    def set_nullspace_reference(self, reference, indices=None):
        """Set an arm-joint nullspace reference for all or selected worlds."""
        target = torch.as_tensor(
            reference, dtype=self._qpos.dtype, device=self._qpos.device
        )
        if target.ndim == 1:
            target = target.unsqueeze(0)
        arm_size = len(self.arm_qpos_ids)
        if indices is None:
            if target.shape == (1, arm_size):
                target = target.expand(self.num_worlds, -1)
            if target.shape != (self.num_worlds, arm_size):
                raise ValueError(
                    "nullspace reference must have shape "
                    f"({arm_size},) or ({self.num_worlds}, {arm_size}), "
                    f"got {tuple(target.shape)}"
                )
            self._initial_arm_qpos.copy_(target)
            return

        idx = torch.as_tensor(indices, dtype=torch.long, device=self._qpos.device)
        if target.shape == (1, arm_size):
            target = target.expand(idx.numel(), -1)
        if target.shape != (idx.numel(), arm_size):
            raise ValueError(
                "partial nullspace reference must have shape "
                f"({arm_size},) or ({idx.numel()}, {arm_size}), "
                f"got {tuple(target.shape)}"
            )
        self._initial_arm_qpos.index_copy_(0, idx, target)

    def reset(self, indices=None, *, nullspace_reference=None):
        """Reset controller state after full or partial environment resets."""
        current = self._qpos.index_select(1, self._arm_qpos)
        if nullspace_reference is None and indices is not None:
            idx = torch.as_tensor(indices, dtype=torch.long, device=self._qpos.device)
            reference = current.index_select(0, idx)
        else:
            reference = current if nullspace_reference is None else nullspace_reference
        self.set_nullspace_reference(reference, indices=indices)
        if indices is None:
            self._gripper_command.zero_()
            self._next_reference_position = None
            self._next_reference_rotation = None
            return
        idx = torch.as_tensor(indices, dtype=torch.long, device=self._qpos.device)
        self._gripper_command.index_fill_(0, idx, 0.0)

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

    def _current_pose(self):
        if self.eef_site_id is not None:
            positions = wp.to_torch(self._d.site_xpos)
            rotations = wp.to_torch(self._d.site_xmat)
            point_id = self.eef_site_id
        else:
            positions = wp.to_torch(self._d.xpos)
            rotations = wp.to_torch(self._d.xmat)
            point_id = self.eef_body_id
        rotation = rotations[:, point_id]
        if rotation.shape[-2:] != (3, 3):
            rotation = rotation.reshape(self.num_worlds, 3, 3)
        return positions[:, point_id], rotation

    def set_next_pose_reference(self, position, rotation, indices=None):
        """Override the next action reference for all or selected worlds."""
        position = torch.as_tensor(
            position, dtype=self._qpos.dtype, device=self._qpos.device
        )
        rotation = torch.as_tensor(
            rotation, dtype=self._qpos.dtype, device=self._qpos.device
        )
        if position.ndim == 1:
            position = position.unsqueeze(0)
        if rotation.ndim == 2:
            rotation = rotation.unsqueeze(0)
        if indices is None:
            if position.shape == (1, 3):
                position = position.expand(self.num_worlds, -1)
            if rotation.shape == (1, 3, 3):
                rotation = rotation.expand(self.num_worlds, -1, -1)
            if position.shape != (self.num_worlds, 3):
                raise ValueError(
                    "pose reference position must have shape (3,) or "
                    f"({self.num_worlds}, 3), got {tuple(position.shape)}"
                )
            if rotation.shape != (self.num_worlds, 3, 3):
                raise ValueError(
                    "pose reference rotation must have shape (3, 3) or "
                    f"({self.num_worlds}, 3, 3), got {tuple(rotation.shape)}"
                )
            self._next_reference_position = position.clone()
            self._next_reference_rotation = rotation.clone()
            return

        idx = torch.as_tensor(indices, dtype=torch.long, device=self._qpos.device)
        if idx.ndim != 1 or idx.numel() == 0:
            raise ValueError("indices must contain at least one world")
        if position.shape == (1, 3):
            position = position.expand(idx.numel(), -1)
        if rotation.shape == (1, 3, 3):
            rotation = rotation.expand(idx.numel(), -1, -1)
        if position.shape != (idx.numel(), 3):
            raise ValueError(
                "partial pose reference position must have shape (3,) or "
                f"({idx.numel()}, 3), got {tuple(position.shape)}"
            )
        if rotation.shape != (idx.numel(), 3, 3):
            raise ValueError(
                "partial pose reference rotation must have shape (3, 3) or "
                f"({idx.numel()}, 3, 3), got {tuple(rotation.shape)}"
            )
        current_position, current_rotation = self._current_pose()
        current_position = current_position.clone()
        current_rotation = current_rotation.clone()
        current_position.index_copy_(0, idx, position)
        current_rotation.index_copy_(0, idx, rotation)
        self._next_reference_position = current_position
        self._next_reference_rotation = current_rotation

    def jacobian(self):
        positions = self._d.site_xpos if self.eef_site_id is not None else self._d.xpos
        point_id = self.eef_site_id if self.eef_site_id is not None else self.eef_body_id
        wp.launch(
            _gather_point,
            dim=self.num_worlds,
            inputs=[positions, point_id],
            outputs=[self._points],
            device=self._points.device,
        )
        mjw.jac(self._m, self._d, self._jacp, self._jacr, self._points, self._body_ids)
        jacp = wp.to_torch(self._jacp).index_select(2, self._arm_dofs)
        jacr = wp.to_torch(self._jacr).index_select(2, self._arm_dofs)
        return torch.cat((jacp, jacr), dim=1)

    def begin_action(self, actions):
        action = self._normalize_actions(actions)
        self._last_normalized_action = action.detach().clone()
        self._action_substep = 0
        position, rotation = self._current_pose()
        if self._next_reference_position is not None:
            reference_position = self._next_reference_position
            reference_rotation = self._next_reference_rotation
            self._next_reference_position = None
            self._next_reference_rotation = None
        else:
            reference_position = position
            reference_rotation = rotation
        self._goal_position = (
            reference_position + action[:, :3] * self.position_scale
        )
        delta_rotation = _axis_angle_to_matrix(action[:, 3:6] * self.rotation_scale)
        self._goal_rotation = delta_rotation @ reference_rotation
        self._goal_gripper = action[:, 6].clone()

    def _arm_mass_matrix_mul_m(self):
        """Return the arm inertia block through the public ``mul_m`` API."""
        columns = []
        for dof_id in self.arm_dof_ids:
            self._mul_rhs_t.zero_()
            self._mul_rhs_t[:, dof_id] = 1.0
            mjw.mul_m(self._m, self._d, self._mul_out, self._mul_rhs)
            columns.append(self._mul_out_t.index_select(1, self._arm_dofs).clone())
        return torch.stack(columns, dim=2)

    def _arm_mass_matrix(self):
        """Gather the symmetric arm block from MJWarp's current sparse inertia."""
        if self._force_public_mass_matrix or not self._arm_mass_gather_supported:
            return self._arm_mass_matrix_mul_m()
        size = len(self.arm_dof_ids)
        mass = self._mass_matrix.index_select(
            1, self._arm_mass_safe_addresses
        ).reshape(self.num_worlds, size, size)
        if not self._arm_mass_all_valid:
            mass = mass * self._arm_mass_valid.reshape(1, size, size)
        return mass

    def substep_controls(self):
        if self._goal_position is None:
            raise RuntimeError("call begin_action(actions) before substep_controls()")
        position, rotation = self._current_pose()
        jacobian = self.jacobian()
        arm_velocity = self._qvel.index_select(1, self._arm_dofs)
        task_velocity = (jacobian @ arm_velocity.unsqueeze(-1)).squeeze(-1)
        pose_error = torch.cat(
            (
                self._goal_position - position,
                _orientation_error(self._goal_rotation, rotation),
            ),
            dim=1,
        )
        desired_wrench = self.kp * pose_error - self.kd * task_velocity

        mass_matrix = self._arm_mass_matrix()
        mass_solve = solve_mass_system(
            mass_matrix,
            jacobian.transpose(1, 2),
            self._arm_mass_matrix_mul_m,
            context=self.diagnostic_context,
        )
        minv_jt = mass_solve.solution
        mass_matrix = mass_solve.effective_mass
        if mass_solve.fallback_worlds:
            self._force_public_mass_matrix = True
            if not self._mass_fallback_reported:
                self._mass_fallback_reported = True
                print(
                    "[osc-mass-fallback] "
                    f"context={self.diagnostic_context or 'unspecified'} "
                    f"worlds={list(mass_solve.fallback_worlds)} "
                    "source=mujoco_warp.mul_m future_substeps=public",
                    flush=True,
                )
        lambda_inv = jacobian @ minv_jt
        if self.uncouple_pos_ori:
            pos_inv = lambda_inv[:, :3, :3]
            ori_inv = lambda_inv[:, 3:, 3:]
            if self.matrix_damping:
                pos_inv = pos_inv + self.matrix_damping * self._eye3[None]
                ori_inv = ori_inv + self.matrix_damping * self._eye3[None]
            force = torch.linalg.pinv(pos_inv) @ desired_wrench[:, :3].unsqueeze(-1)
            torque = torch.linalg.pinv(ori_inv) @ desired_wrench[:, 3:].unsqueeze(-1)
            operational_wrench = torch.cat((force, torque), dim=1).squeeze(-1)
        else:
            full_inv = lambda_inv
            if self.matrix_damping:
                full_inv = full_inv + self.matrix_damping * self._eye6[None]
            operational_wrench = (
                torch.linalg.pinv(full_inv) @ desired_wrench.unsqueeze(-1)
            ).squeeze(-1)
        arm_torque = (jacobian.transpose(1, 2) @ operational_wrench.unsqueeze(-1)).squeeze(-1)
        arm_torque = arm_torque + self._qfrc_bias.index_select(1, self._arm_dofs)

        if self.nullspace_kp > 0:
            lambda_full = torch.linalg.pinv(lambda_inv, rcond=1e-4)
            jbar = minv_jt @ lambda_full
            nullspace = self._eye_arm[None] - jbar @ jacobian
            current_qpos = self._qpos.index_select(1, self._arm_qpos)
            null_acc = (
                self.nullspace_kp * (self._initial_arm_qpos - current_qpos)
                - self.nullspace_kd * arm_velocity
            )
            pose_torque = (mass_matrix @ null_acc.unsqueeze(-1)).squeeze(-1)
            arm_torque = arm_torque + (
                nullspace.transpose(1, 2) @ pose_torque.unsqueeze(-1)
            ).squeeze(-1)

        controls = torch.zeros(
            (self.num_worlds, self.mjm.nu), dtype=torch.float32, device=self._qpos.device
        )
        controls[:, self._arm_actuators] = arm_torque
        self._gripper_command.add_(
            self.gripper_action_step
            * torch.sign(self._goal_gripper[:, None])
            * self._gripper_close_direction[None]
        )
        self._gripper_command.clamp_(-1.0, 1.0)
        controls[:, self._gripper_actuators] = (
            self._gripper_bias[None]
            + self._gripper_weight[None] * self._gripper_command
        )
        self._action_substep += 1
        return torch.maximum(
            torch.minimum(controls, self._ctrl_upper[None]), self._ctrl_lower[None]
        )
