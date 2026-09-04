#!/usr/bin/env python3
"""
Convert LIBERO HDF5 expert datasets to RLDS (TFRecord) format for OpenVLA-OFT.

THIS SCRIPT CREATES A FULL TFDS-COMPATIBLE STRUCTURE so tfds.builder() works:

  {output_dir}/{rlds_name}/1.0.0/
    features.json       -- TFDS FeatureConnector config
    dataset_info.json   -- Dataset metadata including splits
    *.tfrecord          -- Sharded trajectory data

Usage:
    source ~/miniconda3/bin/activate openvla-oft
    # Convert one suite:
    python scripts/convert_hdf5_to_rlds.py --suite libero_spatial
    # Convert all 5 suites:
    python scripts/convert_hdf5_to_rlds.py --all

Output goes to: ~/openvla-oft/datasets/rlds/
"""

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
import tqdm
from libero.libero import benchmark


def _project_root() -> str:
    """Repo root, from PROJECT_ROOT or by walking up from this file.

    The literal string "${PROJECT_ROOT:-$HOME/openvla-oft}" used to sit here as
    an argparse DEFAULT -- shell syntax inside a Python string, which expands to
    nothing. Running without the flag produced a directory with that name.
    """
    env = os.environ.get("PROJECT_ROOT")
    if env:
        return env
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", ".."))



# --- Helper to auto-generate features.json per suite ---

def _generate_features_json(image_size=(128, 128, 3), action_dim=7, state_dim=8):
    """Generate features.json for TFDS-compatible RLDS.
    We use raw JSON to avoid in-process numpy type issues.
    """
    import tensorflow_datasets as tfds
    from tensorflow_datasets.core.features import features_dict, tensor_feature, text_feature

    steps_f = features_dict.FeaturesDict({
        'action': tensor_feature.Tensor(shape=(None, action_dim), dtype=np.float32),
        'is_first': tensor_feature.Tensor(shape=(None,), dtype=np.bool_),
        'is_last': tensor_feature.Tensor(shape=(None,), dtype=np.bool_),
        'is_terminal': tensor_feature.Tensor(shape=(None,), dtype=np.bool_),
        'observation': features_dict.FeaturesDict({
            'image': tensor_feature.Tensor(shape=(None, *image_size), dtype=np.uint8),
            'wrist_image': tensor_feature.Tensor(shape=(None, *image_size), dtype=np.uint8),
            'state': tensor_feature.Tensor(shape=(None, state_dim), dtype=np.float32),
        }),
        'language_instruction': text_feature.Text(),
    })
    ep_f = features_dict.FeaturesDict({'steps': steps_f})
    return ep_f.to_json()


# --- Suite metadata ---

SUITE_TO_CONFIG = {
    "libero_spatial": "libero_spatial_no_noops",
    "libero_object": "libero_object_no_noops",
    "libero_goal": "libero_goal_no_noops",
    "libero_10": "libero_10_no_noops",
    "libero_90": "libero_90_no_noops",
}

NUM_SHARDS = 8  # more shards for better I/O parallelism


def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _serialize_tensor(tensor: np.ndarray) -> bytes:
    return tf.io.serialize_tensor(tf.convert_to_tensor(tensor)).numpy()


def rotate_180(img: np.ndarray) -> np.ndarray:
    return np.rot90(img, k=2, axes=(0, 1))


def make_tf_example(traj: dict) -> tf.train.Example:
    feature = {
        "steps/action": _bytes_feature(_serialize_tensor(traj["action"])),
        "steps/is_first": _bytes_feature(_serialize_tensor(traj["is_first"])),
        "steps/is_last": _bytes_feature(_serialize_tensor(traj["is_last"])),
        "steps/is_terminal": _bytes_feature(_serialize_tensor(traj["is_terminal"])),
        "steps/observation/image": _bytes_feature(_serialize_tensor(traj["obs_image"])),
        "steps/observation/wrist_image": _bytes_feature(_serialize_tensor(traj["obs_wrist_image"])),
        "steps/observation/state": _bytes_feature(_serialize_tensor(traj["obs_state"])),
        "steps/language_instruction": _bytes_feature(traj["language_instruction"].encode("utf-8")),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def process_suite(suite_name: str, hdf5_dir: str, output_base: str):
    rlds_name = SUITE_TO_CONFIG[suite_name]
    output_dir = Path(output_base) / rlds_name / "1.0.0"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get task descriptions
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict[suite_name]()
    task_map = {}
    for i in range(task_suite.n_tasks):
        task = task_suite.get_task(i)
        task_map[task.name] = task.language

    hdf5_path = Path(hdf5_dir) / suite_name
    hdf5_files = sorted(hdf5_path.glob("*_demo.hdf5"))
    print(f"[{suite_name}] Found {len(hdf5_files)} HDF5 files")

    # Collect all trajectories
    all_trajs = []
    total_frames = 0

    for hdf5_file in tqdm.tqdm(hdf5_files, desc=f"  Reading {suite_name}"):
        task_name = hdf5_file.stem.replace("_demo", "")
        language = task_map.get(task_name, task_name.replace("_", " "))

        with h5py.File(hdf5_file, "r") as f:
            data = f["data"]
            for demo_key in sorted(data.keys(), key=lambda k: int(k.split("_")[1])):
                demo = data[demo_key]
                actions = demo["actions"][()].astype(np.float32)
                obs = demo["obs"]
                agentview = obs["agentview_rgb"][()]
                wrist = obs["eye_in_hand_rgb"][()]
                ee_pos = obs["ee_pos"][()].astype(np.float32)
                ee_ori = obs["ee_ori"][()].astype(np.float32)
                gripper = obs["gripper_states"][()].astype(np.float32)

                T = actions.shape[0]

                # Rotate 180° (as upstream notes)
                agentview_rot = np.stack([rotate_180(img) for img in agentview], axis=0)
                wrist_rot = np.stack([rotate_180(img) for img in wrist], axis=0)

                # State: eef_pos(3) + ee_ori(3) + gripper(2) = 8
                state = np.concatenate([ee_pos, ee_ori, gripper], axis=1)

                is_first = np.zeros(T, dtype=np.bool_)
                is_first[0] = True
                is_last = np.zeros(T, dtype=np.bool_)
                is_last[-1] = True
                is_terminal = np.zeros(T, dtype=np.bool_)
                is_terminal[-1] = True

                all_trajs.append({
                    "action": actions, "obs_image": agentview_rot,
                    "obs_wrist_image": wrist_rot, "obs_state": state,
                    "language_instruction": language,
                    "is_first": is_first, "is_last": is_last, "is_terminal": is_terminal,
                })
                total_frames += T

    total_eps = len(all_trajs)
    print(f"  Total: {total_eps} episodes, {total_frames} frames")

    # Shuffle
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(all_trajs))
    all_trajs = [all_trajs[i] for i in perm]

    # All data as train

    def write_shards(trajs, split_name, num_shards):
        shard_size = max(1, len(trajs) // num_shards)
        for si in range(num_shards):
            start = si * shard_size
            end = start + shard_size if si < num_shards - 1 else len(trajs)
            if start >= len(trajs):
                break
            shard_path = output_dir / f"{rlds_name}-{split_name}-{si:05d}-of-{num_shards:05d}.tfrecord"
            with tf.io.TFRecordWriter(str(shard_path)) as writer:
                for traj in trajs[start:end]:
                    ex = make_tf_example(traj)
                    writer.write(ex.SerializeToString())
        print(f"  Wrote {split_name}: {len(trajs)} episodes -> {num_shards} shards")

    write_shards(all_trajs, "train", NUM_SHARDS)

    # Write features.json
    features_json = _generate_features_json()
    with open(output_dir / "features.json", "w") as f:
        json.dump(features_json, f, indent=2)

    # Write dataset_info.json using TFDS proto format
    from tensorflow_datasets.core.proto import dataset_info_pb2
    from google.protobuf import json_format
    info_proto = dataset_info_pb2.DatasetInfo()
    info_proto.name = rlds_name
    info_proto.description = f"LIBERO {suite_name} expert demonstrations (no-noops). Converted from HDF5 to RLDS."
    info_proto.version = "1.0.0"
    info_proto.citation = "Bo Liu, et al. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. NeurIPS 2023."
    si = info_proto.splits.add()
    si.name = "train"
    si.statistics.num_examples = total_eps
    with open(output_dir / "dataset_info.json", "w") as f:
        f.write(json_format.MessageToJson(info_proto, preserving_proto_field_name=True))

    total_disk_mb = sum(f.stat().st_size for f in output_dir.glob("*.tfrecord")) / (1024 * 1024)
    print(f"  Done! {output_dir}  ({total_disk_mb:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description="HDF5 → RLDS (TFDS) converter")
    parser.add_argument("--suite", type=str, default=None, choices=list(SUITE_TO_CONFIG.keys()))
    parser.add_argument("--all", action="store_true", help="Convert all 5 suites")
    parser.add_argument("--hdf5_dir", type=str,
                        default=os.path.join(_project_root(), "LIBERO", "libero", "datasets"))
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(_project_root(), "datasets", "rlds"))
    args = parser.parse_args()

    if args.all:
        suites = list(SUITE_TO_CONFIG.keys())
    elif args.suite:
        suites = [args.suite]
    else:
        parser.print_help()
        sys.exit(1)

    for s in suites:
        process_suite(s, args.hdf5_dir, args.output_dir)
        print()

    print("All done! RLDS datasets are at:", args.output_dir)


if __name__ == "__main__":
    main()
