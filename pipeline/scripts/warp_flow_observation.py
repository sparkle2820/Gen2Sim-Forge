#!/usr/bin/env python3
"""GPU observation adapter from MJWarp state to flow_matching inputs."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from warp_libero_reward import _resolve_manipulator_parts
from warp_osc_adapter import _auto_eef_site, _names_to_ids


def _quat_wxyz_to_axis_angle(quaternion):
    """Match flow_matching ``_quat2axisangle`` without canonicalizing signs."""
    scalar = quaternion[:, 0].clamp(-1.0, 1.0)
    denominator = torch.sqrt((1.0 - scalar * scalar).clamp(min=0.0))
    scale = 2.0 * torch.acos(scalar) / denominator.clamp(min=1e-8)
    axis_angle = quaternion[:, 1:] * scale[:, None]
    return torch.where(
        (denominator < 1e-8)[:, None], torch.zeros_like(axis_angle), axis_angle
    )


def _auto_orientation_body(mjm, site_body_id):
    """Find the robot hand body above a mounted gripper subtree."""
    body_id = int(site_body_id)
    gripper_tokens = ("gripper", "finger", "eef")
    while body_id > 0:
        name = (
            mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        ).lower()
        if not any(token in name for token in gripper_tokens):
            return body_id
        body_id = int(mjm.body_parentid[body_id])
    raise ValueError(
        "could not auto-resolve the robot orientation body above the gripper; "
        "pass orientation_body explicitly"
    )


class WarpFlowObservation:
    """Produce flow_matching proprio and paired image tensors from MJWarp."""

    def __init__(
        self,
        env,
        *,
        eef_site: Optional[str] = None,
        eef_body: Optional[str] = None,
        orientation_body: Optional[str] = None,
        gripper_joints: Optional[Sequence[str]] = None,
        resolution: int = 256,
        main_camera: str = "agentview",
        wrist_camera: str = "robot0_eye_in_hand",
        render_kwargs: Optional[dict] = None,
        image_gain: float = 1.0,
        image_bias: float = 0.0,
    ):
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        if not math.isfinite(image_gain) or image_gain <= 0:
            raise ValueError("image_gain must be finite and positive")
        if not math.isfinite(image_bias):
            raise ValueError("image_bias must be finite")
        self.env = env
        self.mjm = env.mjm
        self.resolution = int(resolution)
        self.main_camera = str(main_camera)
        self.wrist_camera = str(wrist_camera)
        explicit_gripper = tuple(gripper_joints) if gripper_joints is not None else None
        resolved_eef, _, resolved_gripper = _resolve_manipulator_parts(
            self.mjm, eef_body, None, explicit_gripper
        )
        self.gripper_joint_ids = tuple(int(value) for value in resolved_gripper)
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
        if orientation_body is not None:
            self.orientation_body_id = _names_to_ids(
                self.mjm,
                mujoco.mjtObj.mjOBJ_BODY,
                [orientation_body],
                "orientation body",
            )[0]
        else:
            self.orientation_body_id = _auto_orientation_body(
                self.mjm, self.eef_body_id
            )
        self._gripper_qpos_ids = torch.as_tensor(
            [int(self.mjm.jnt_qposadr[jid]) for jid in self.gripper_joint_ids],
            dtype=torch.long,
            device=wp.to_torch(self.env._d.qpos).device,
        )
        self._qpos = wp.to_torch(self.env._d.qpos)
        self._render_kwargs = dict(render_kwargs or {})
        self.image_gain = float(image_gain)
        self.image_bias = float(image_bias)
        self._render_context = None
        self._rgb_outputs = None

    @property
    def torch_device(self):
        return self._qpos.device

    def proprio(self):
        """Return ``(N, 8)`` EEF position, axis-angle, and two gripper qpos."""
        position = (
            wp.to_torch(self.env._d.site_xpos)[:, self.eef_site_id]
            if self.eef_site_id is not None
            else wp.to_torch(self.env._d.xpos)[:, self.eef_body_id]
        )
        # MJWarp mirrors MuJoCo's xquat storage as wxyz. Keep its sign: the flow
        # checkpoint was trained on robosuite's non-canonicalized quaternion.
        quaternion_wxyz = wp.to_torch(self.env._d.xquat)[:, self.orientation_body_id]
        axis_angle = _quat_wxyz_to_axis_angle(quaternion_wxyz)
        gripper = self._qpos.index_select(1, self._gripper_qpos_ids)
        state = torch.cat((position, axis_angle, gripper), dim=1)
        if state.shape != (self.env.N, 8):
            raise RuntimeError(f"flow proprio must be ({self.env.N}, 8), got {state.shape}")
        return state

    def _ensure_render_context(self):
        if self._render_context is not None:
            return
        camera_ids = []
        for camera in (self.main_camera, self.wrist_camera):
            camera_id = mujoco.mj_name2id(
                self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, camera
            )
            if camera_id < 0:
                available = [
                    mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, index)
                    for index in range(self.mjm.ncam)
                ]
                raise KeyError(f"camera {camera!r} not found; available: {available}")
            camera_ids.append(camera_id)
        if camera_ids[0] == camera_ids[1]:
            raise ValueError("main_camera and wrist_camera must be distinct")
        active = [False] * self.mjm.ncam
        for camera_id in camera_ids:
            active[camera_id] = True
        kwargs = {
            "use_shadows": False,
            "enabled_geom_groups": [1],
            **self._render_kwargs,
        }
        self._render_context = mjw.create_render_context(
            self.mjm,
            nworld=self.env.N,
            cam_res=(self.resolution, self.resolution),
            render_rgb=True,
            render_depth=False,
            cam_active=active,
            **kwargs,
        )
        self._rgb_outputs = (
            wp.zeros(
                (self.env.N, self.resolution, self.resolution),
                dtype=wp.vec3,
                device=self.env._d.qpos.device,
            ),
            wp.zeros(
                (self.env.N, self.resolution, self.resolution),
                dtype=wp.vec3,
                device=self.env._d.qpos.device,
            ),
        )

    def images(self):
        """Return paired ``(N, 3, H, W)`` bf16-ready float CUDA tensors."""
        self._ensure_render_context()
        mjw.refit_bvh(self.env._m, self.env._d, self._render_context)
        mjw.render(self.env._m, self.env._d, self._render_context)
        mjw.get_rgb(self._render_context, 0, self._rgb_outputs[0])
        mjw.get_rgb(self._render_context, 1, self._rgb_outputs[1])
        main = wp.to_torch(self._rgb_outputs[0])
        wrist = wp.to_torch(self._rgb_outputs[1])
        if self.image_gain != 1.0 or self.image_bias != 0.0:
            main = (main * self.image_gain + self.image_bias).clamp(0.0, 1.0)
            wrist = (wrist * self.image_gain + self.image_bias).clamp(0.0, 1.0)
        main = main.permute(0, 3, 1, 2).contiguous()
        wrist = wrist.permute(0, 3, 1, 2).contiguous()
        expected = (self.env.N, 3, self.resolution, self.resolution)
        if tuple(main.shape) != expected or tuple(wrist.shape) != expected:
            raise RuntimeError(
                f"flow images must both be {expected}, got {main.shape} and {wrist.shape}"
            )
        return main, wrist

    def close(self):
        self._render_context = None
        self._rgb_outputs = None
