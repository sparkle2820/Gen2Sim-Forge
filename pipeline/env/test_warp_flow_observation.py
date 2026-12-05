#!/usr/bin/env python3
"""Cross-engine gate for flow proprio and MJWarp paired camera tensors."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import mujoco
import numpy as np
import torch
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_flow_observation import WarpFlowObservation
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--save_dir", default=None)
    parser.add_argument("--save_cpu_images", action="store_true")
    return parser.parse_args()


def quat_xyzw_to_axis_angle(quat):
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * (2.0 * np.arccos(quat[3]) / den)


def main():
    args = parse_args()
    wp.set_device(args.device)
    model, inits, task, model_xml = libero_model_and_inits(args.suite, args.task_id)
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
    adapter = WarpFlowObservation(env, resolution=args.resolution)
    warp_state = adapter.proprio().detach().cpu().numpy()
    qpos = env._d.qpos.numpy()
    qvel = env._d.qvel.numpy()
    cpu_state = []
    for world_id in range(args.worlds):
        data = mujoco.MjData(model)
        data.qpos[:] = qpos[world_id]
        data.qvel[:] = qvel[world_id]
        mujoco.mj_forward(model, data)
        quat_wxyz = data.xquat[adapter.orientation_body_id]
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        gripper_qpos = qpos[world_id, adapter._gripper_qpos_ids.cpu().numpy()]
        cpu_state.append(
            np.concatenate(
                (
                    data.site_xpos[adapter.eef_site_id],
                    quat_xyzw_to_axis_angle(quat_xyzw),
                    gripper_qpos,
                )
            )
        )
    cpu_state = np.asarray(cpu_state, dtype=np.float32)
    state_error = float(np.max(np.abs(warp_state - cpu_state)))
    if state_error > 2e-5:
        raise AssertionError(f"CPU/MJWarp flow proprio mismatch: {state_error:.3e}")

    main, wrist = adapter.images()
    expected = (args.worlds, 3, args.resolution, args.resolution)
    if tuple(main.shape) != expected or tuple(wrist.shape) != expected:
        raise AssertionError(f"unexpected image shapes {main.shape}, {wrist.shape}")
    if main.device != adapter.torch_device or wrist.device != adapter.torch_device:
        raise AssertionError("MJWarp image tensors left the selected CUDA device")
    for name, image in (("main", main), ("wrist", wrist)):
        if not torch.isfinite(image).all():
            raise AssertionError(f"{name} image contains non-finite pixels")
        if image.min().item() < 0 or image.max().item() > 1:
            raise AssertionError(f"{name} image outside [0,1]")
        if image.std().item() < 1e-3:
            raise AssertionError(f"{name} image is blank or nearly constant")
    camera_difference = float(torch.mean(torch.abs(main - wrist)).item())
    if camera_difference < 1e-3:
        raise AssertionError("main and wrist cameras produced indistinguishable images")

    if args.save_dir:
        from PIL import Image

        os.makedirs(args.save_dir, exist_ok=True)
        for name, tensor in (("mjwarp_agentview", main[0]), ("mjwarp_wrist", wrist[0])):
            image = (
                tensor.permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            )
            Image.fromarray(image).save(os.path.join(args.save_dir, name + ".png"))
        if args.save_cpu_images:
            from libero.libero import get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            bddl = os.path.join(
                get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
            )
            cpu_env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=args.resolution,
                camera_widths=args.resolution,
            )
            cpu_env.reset_from_xml_string(model_xml)
            cpu_obs = cpu_env.set_init_state(inits[0])
            for key, name in (
                ("agentview_image", "cpu_agentview"),
                ("robot0_eye_in_hand_image", "cpu_wrist"),
            ):
                raw = np.asarray(cpu_obs[key])
                Image.fromarray(raw).save(os.path.join(args.save_dir, name + "_raw.png"))
                flow_image = np.ascontiguousarray(raw[::-1, ::-1])
                Image.fromarray(flow_image).save(
                    os.path.join(args.save_dir, name + "_flow.png")
                )
            cpu_env.close()

    print(f"task: {task.language}")
    print(f"model_xml_sha256={hashlib.sha256(model_xml.encode()).hexdigest()}")
    print(f"CPU-vs-MJWarp flow proprio max error: {state_error:.3e}")
    print(
        f"device={adapter.torch_device} image_shape={tuple(main.shape)} "
        f"main_range=({main.min().item():.4f},{main.max().item():.4f}) "
        f"wrist_range=({wrist.min().item():.4f},{wrist.max().item():.4f}) "
        f"camera_mean_abs_difference={camera_difference:.4f}"
    )
    print("paired MJWarp CUDA camera tensors finite/nonblank/distinct PASS")
    adapter.close()
    env.close()


if __name__ == "__main__":
    main()
