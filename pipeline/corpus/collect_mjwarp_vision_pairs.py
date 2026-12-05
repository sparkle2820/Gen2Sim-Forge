#!/usr/bin/env python3
"""Collect exact-state CPU MuJoCo and MJWarp image pairs for vision adaptation."""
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
from flow_mjwarp_frozen_eval import atomic_json_dump, load_task_and_inits, make_cpu_checker
from warp_flow_observation import WarpFlowObservation
from warp_vec_env import WarpVecEnv
from contracts import to_policy_frame_cpu


CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--demo_ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--samples_per_demo", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--control_freq", type=float, default=20.0)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_demo_ids(text: str) -> list[int]:
    values = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not values or min(values) < 0 or len(values) != len(set(values)):
        raise ValueError("demo_ids must be a nonempty list of unique nonnegative ids")
    return values


def selected_states(
    dataset: Path,
    demo_ids: list[int],
    samples_per_demo: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = []
    selected_demos = []
    selected_frames = []
    with h5py.File(dataset, "r") as handle:
        data = handle.get("data")
        if data is None:
            raise KeyError(f"dataset has no data group: {dataset}")
        for demo_id in demo_ids:
            key = f"demo_{demo_id}"
            if key not in data or "states" not in data[key]:
                raise KeyError(f"dataset is missing {key}/states")
            demo_states = np.asarray(data[key]["states"], dtype=np.float32)
            if demo_states.ndim != 2 or len(demo_states) < samples_per_demo:
                raise ValueError(
                    f"{key} has shape {demo_states.shape}; cannot select "
                    f"{samples_per_demo} unique frames"
                )
            frame_ids = np.linspace(
                0, len(demo_states) - 1, samples_per_demo, dtype=np.int64
            )
            if len(np.unique(frame_ids)) != samples_per_demo:
                raise RuntimeError(f"frame selection unexpectedly repeated in {key}")
            states.append(demo_states[frame_ids])
            selected_demos.extend([demo_id] * samples_per_demo)
            selected_frames.extend(frame_ids.tolist())
    return (
        np.concatenate(states, axis=0),
        np.asarray(selected_demos, dtype=np.int32),
        np.asarray(selected_frames, dtype=np.int32),
    )


def make_cpu_renderer(task, resolution: int, model_xml: str):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    renderer = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    renderer.reset_from_xml_string(model_xml)
    return renderer


def cpu_images(renderer, flattened_state: np.ndarray) -> np.ndarray:
    observation = renderer.set_init_state(flattened_state)
    images = []
    for key in CAMERA_KEYS:
        raw = np.asarray(observation[key], dtype=np.uint8)
        images.append(to_policy_frame_cpu(raw))
    return np.stack(images)


def create_image_dataset(handle, name: str, count: int, resolution: int):
    return handle.create_dataset(
        name,
        shape=(count, 2, resolution, resolution, 3),
        dtype=np.uint8,
        chunks=(1, 2, resolution, resolution, 3),
        compression="gzip",
        compression_opts=1,
        shuffle=True,
    )


def main() -> None:
    args = parse_args()
    demo_ids = parse_demo_ids(args.demo_ids)
    if args.samples_per_demo < 1 or args.batch_size < 1 or args.resolution < 1:
        raise ValueError("sample, batch, and resolution values must be positive")
    if args.control_freq <= 0 or args.model_seed < 0:
        raise ValueError("control_freq must be positive and model_seed nonnegative")
    if os.environ.get("MUJOCO_GL", "").lower() != "osmesa":
        raise RuntimeError("paired CPU rendering requires MUJOCO_GL=osmesa")

    dataset = Path(args.dataset).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    manifest = (
        Path(args.manifest).expanduser().resolve()
        if args.manifest
        else output.with_suffix(output.suffix + ".manifest.json")
    )
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    states, source_demo_ids, source_frame_ids = selected_states(
        dataset, demo_ids, args.samples_per_demo
    )
    task, inits = load_task_and_inits(args.suite, args.task_id)
    checker = make_cpu_checker(task, args.control_freq, args.model_seed)
    model_xml = checker.sim.model.get_xml()
    model = mujoco.MjModel.from_xml_string(model_xml)
    expected_width = 1 + model.nq + model.nv
    if states.shape[1] != expected_width:
        raise ValueError(
            f"state width mismatch: dataset={states.shape[1]} model={expected_width}"
        )

    wp.set_device(args.device)
    torch_device = torch.device(wp.device_to_torch(wp.get_device()))
    if torch_device.type != "cuda":
        raise RuntimeError("MJWarp pair collection requires a CUDA device")
    torch.cuda.set_device(torch_device)

    count = len(states)
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    env = None
    observation = None
    cpu_renderer = None
    try:
        env = WarpVecEnv(
            model,
            args.batch_size,
            init_states=inits,
            substeps=1,
            nconmax_per_world=args.con,
            njmax_per_world=args.jac,
            use_cuda_graph=False,
            seed=0,
        )
        observation = WarpFlowObservation(env, resolution=args.resolution)
        cpu_renderer = make_cpu_renderer(task, args.resolution, model_xml)

        with h5py.File(temporary, "w") as handle:
            cpu_output = create_image_dataset(
                handle, "cpu_images", count, args.resolution
            )
            warp_output = create_image_dataset(
                handle, "mjwarp_images", count, args.resolution
            )
            handle.create_dataset("states", data=states, compression="gzip")
            handle.create_dataset("demo_ids", data=source_demo_ids)
            handle.create_dataset("frame_ids", data=source_frame_ids)
            handle.attrs["format_version"] = 1
            handle.attrs["camera_order"] = json.dumps(
                ["agentview", "robot0_eye_in_hand"]
            )
            handle.attrs["cpu_image_transform"] = "raw[::-1,::-1]"
            handle.attrs["mjwarp_image_transform"] = "raw; apply hflip for policy"
            handle.attrs["model_xml_sha256"] = hashlib.sha256(
                model_xml.encode()
            ).hexdigest()

            for start in range(0, count, args.batch_size):
                stop = min(start + args.batch_size, count)
                valid = stop - start
                batch = states[start:stop]
                if valid < args.batch_size:
                    pad = np.repeat(batch[-1:], args.batch_size - valid, axis=0)
                    batch = np.concatenate((batch, pad), axis=0)
                qpos = batch[:, 1 : 1 + model.nq]
                qvel = batch[:, 1 + model.nq : 1 + model.nq + model.nv]
                env.set_state(qpos, qvel)
                with torch.inference_mode():
                    main, wrist = observation.images()
                    warp_batch = (
                        torch.stack((main, wrist), dim=1)[:valid]
                        .permute(0, 1, 3, 4, 2)
                        .clamp(0, 1)
                        .mul(255)
                        .round()
                        .byte()
                        .cpu()
                        .numpy()
                    )
                cpu_batch = np.stack(
                    [cpu_images(cpu_renderer, state) for state in states[start:stop]]
                )
                warp_output[start:stop] = warp_batch
                cpu_output[start:stop] = cpu_batch
                handle.flush()
                print(f"pairs={stop}/{count}", flush=True)
        os.replace(temporary, output)

        import mujoco_warp as mjw

        payload = {
            "format_version": 1,
            "purpose": "exact_state_cpu_mujoco_mjwarp_vision_pairs",
            "output": str(output),
            "output_sha256": sha256_file(output),
            "dataset": str(dataset),
            "dataset_sha256": sha256_file(dataset),
            "suite": args.suite,
            "task_id": args.task_id,
            "task_language": task.language,
            "demo_ids": demo_ids,
            "samples_per_demo": args.samples_per_demo,
            "sample_count": count,
            "resolution": args.resolution,
            "camera_order": ["agentview", "robot0_eye_in_hand"],
            "cpu_image_transform": "raw[::-1,::-1]",
            "mjwarp_policy_transform": "hflip",
            "model_seed": args.model_seed,
            "model_xml_sha256": hashlib.sha256(model_xml.encode()).hexdigest(),
            "mujoco_version": mujoco.__version__,
            "mujoco_warp_version": getattr(mjw, "__version__", None),
            "source_assets_modified": False,
        }
        atomic_json_dump(payload, manifest)
        print(json.dumps(payload, sort_keys=True))
    finally:
        if temporary.exists():
            temporary.unlink()
        if cpu_renderer is not None:
            cpu_renderer.close()
        if observation is not None:
            observation.close()
        if env is not None:
            env.close()
        checker.close()


if __name__ == "__main__":
    main()
