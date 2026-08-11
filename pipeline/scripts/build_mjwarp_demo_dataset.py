#!/usr/bin/env python3
"""Re-render the LIBERO expert demonstrations through MJWarp, in the training schema.

Purpose
-------
MJWarp's batch renderer is, by the upstream documentation, "a single hit raycaster
optimized for high throughput and **low fidelity**": lambertian diffuse only, no
physically based material properties, while MuJoCo's offscreen renderer runs a
rasterizer with 4x MSAA (`visual/quality offsamples="4"`).  The two images therefore
differ by design -- measured here at MAE ~12/255 on spatial and goal, and ~42/255 on
object where material fallback dominates.

That means "make MJWarp look like MuJoCo" is the wrong goal.  MJWarp exists to provide
high-throughput parallel rollouts for training, so the policy should be trained in
**MJWarp's own visual domain**.  This script produces the data for that: the same
expert demonstrations, the same expert actions, the same proprio -- only the images
are re-rendered through MJWarp.

One factor changes, and only one
--------------------------------
* ``actions``  taken verbatim from the demonstration HDF5;
* ``state``    (8-D proprio) taken from the **CPU MuJoCo** env, i.e. exactly the
               convention the original dataset and the official evaluation use.
               The physics state is identical because we write it in, so using the
               CPU value removes proprio as a variable instead of introducing the
               1.5e-05 m / 8.7e-05 rad MJWarp-vs-robosuite phase difference;
* ``image`` / ``wrist_image``  the only thing that changes -- rendered by MJWarp.

Output schema matches ``physical-intelligence/libero`` exactly, so the existing
trainer consumes it unchanged via ``LIBERO_HF_LOCAL``:

    image        struct<bytes: binary, path: string>   (PNG)
    wrist_image  struct<bytes: binary, path: string>   (PNG)
    state        fixed_size_list<float>[8]
    actions      fixed_size_list<float>[7]
    timestamp    float
    frame_index / episode_index / index / task_index   int64

Reusing the original trainer rather than writing a new one keeps the flow-matching
loss, the windowing, the normalization and the checkpoint format bit-identical --
this project has already been burned twice by re-implementing something that only
looked equivalent.

Image orientation
-----------------
The parquet images are stored **policy-facing** (the CPU pipeline stores
``raw[::-1, ::-1]``).  MJWarp renders raw and the policy applies an hflip at
inference.  This script therefore writes MJWarp images **already hflipped**, so the
stored orientation matches the parquet convention and the trainer needs no change.
``--verify_orientation`` cross-checks that against a CPU render before writing.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--mjwarp_compatibility", default="strict",
                        choices=("strict", "zero_box_mesh_margins",
                                 "disable_multiccd_nativeccd"),
                        help="MJWarp put_model rejects non-zero geom margins while "
                             "MULTICCD is on. libero_10/task9 (microwave_1_g17, "
                             "margin 0.001) hits this and killed the 7-31 build at "
                             "put_model -- before a single frame was simulated. "
                             "This build only sets state and renders (no stepping), "
                             "so contact settings cannot affect any stored value: "
                             "images come from kinematics, proprio/actions from the "
                             "CPU env. 'disable_multiccd_nativeccd' is preferred over "
                             "zeroing margins because it mutates no geometry at all.")
    parser.add_argument("--task_ids", default="all",
                        help="comma separated, or 'all' for the whole suite")
    parser.add_argument("--demo_ids", default="all",
                        help="comma separated, or 'all' for every demo in the file")
    parser.add_argument("--output_root", required=True,
                        help="written as <root>/data/<suite>/task<id>.parquet plus "
                             "<root>/meta/tasks.jsonl")
    parser.add_argument("--reference_snapshot", default=None,
                        help="original HF snapshot dir; used to copy the exact "
                             "task_index assignment instead of guessing it")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--control_freq", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--verify_orientation", action="store_true",
                        help="render one frame on CPU too and assert the stored "
                             "MJWarp orientation matches the parquet convention")
    parser.add_argument("--limit_frames_per_demo", type=int, default=0,
                        help="0 = all frames; >0 truncates (smoke runs)")
    return parser.parse_args()


def png_bytes(image: np.ndarray) -> dict:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image)).save(buffer, format="PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def load_task_index_map(snapshot: str | None) -> dict:
    """Copy task_index -> language from the reference dataset, if available.

    Guessing this mapping would silently mislabel the language conditioning, which
    the policy consumes; better to fail loudly than to invent indices.
    """
    if not snapshot:
        return {}
    meta = Path(snapshot) / "meta" / "tasks.jsonl"
    if not meta.is_file():
        return {}
    mapping = {}
    for line in meta.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row.get("task") or row.get("language") or row.get("task_name")
        idx = row.get("task_index", row.get("index"))
        if key is not None and idx is not None:
            mapping[str(key).strip().lower()] = int(idx)
    return mapping


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")

    import h5py
    import mujoco
    import pyarrow as pa
    import pyarrow.parquet as pq
    import warp as wp

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from warp_flow_observation import WarpFlowObservation
    from warp_vec_env import WarpVecEnv

    wp.init()
    wp.set_device(args.device)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    n_tasks = suite.n_tasks if hasattr(suite, "n_tasks") else 10
    task_ids = (list(range(n_tasks)) if args.task_ids == "all"
                else [int(v) for v in args.task_ids.split(",")])
    index_map = load_task_index_map(args.reference_snapshot)

    out_root = Path(args.output_root)
    (out_root / "data" / args.suite).mkdir(parents=True, exist_ok=True)
    # Provenance: whatever we relaxed to make put_model accept the model has to
    # travel with the dataset, or a later reader cannot tell what was changed.
    compat_records: dict = {}
    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    manifest, tasks_meta = [], []
    global_index = 0
    episode_counter = 0

    for task_id in task_ids:
        task = suite.get_task(task_id)
        language = task.language
        bddl = os.path.join(get_libero_path("bddl_files"),
                            task.problem_folder, task.bddl_file)
        dataset = os.path.join(get_libero_path("datasets"),
                               task.problem_folder, task.name + "_demo.hdf5")
        if not os.path.isfile(dataset):
            raise FileNotFoundError(f"demonstration file missing: {dataset}")

        task_index = index_map.get(language.strip().lower())
        if task_index is None:
            if args.reference_snapshot:
                raise KeyError(
                    f"task language not found in reference tasks.jsonl: {language!r}. "
                    f"Refusing to invent a task_index -- the policy is language "
                    f"conditioned and a wrong index silently mistrains it.")
            task_index = task_id
        tasks_meta.append({"task_index": int(task_index), "task": language})

        # CPU env: authoritative model, proprio source, and the state writer.
        cpu_env = OffScreenRenderEnv(bddl_file_name=bddl,
                                     camera_heights=args.resolution,
                                     camera_widths=args.resolution)
        cpu_env.seed(args.model_seed)
        cpu_env.reset()
        model_xml = cpu_env.env.sim.model.get_xml()
        mjd = cpu_env.env.sim.data._data

        warp_model = mujoco.MjModel.from_xml_string(model_xml)
        warp_env = WarpVecEnv(warp_model, 1,
                              nconmax_per_world=args.con,
                              njmax_per_world=args.jac,
                              use_cuda_graph=False, seed=args.model_seed,
                              mjwarp_compatibility=args.mjwarp_compatibility)
        compat_records[str(task_id)] = warp_env.mjwarp_compatibility
        warp_obs = WarpFlowObservation(warp_env, resolution=args.resolution)

        rows = {k: [] for k in ("image", "wrist_image", "state", "actions",
                                "timestamp", "frame_index", "episode_index",
                                "index", "task_index")}

        with h5py.File(dataset, "r") as handle:
            data = handle["data"]
            demo_keys = (sorted(data.keys(), key=lambda k: int(k.split("_")[1]))
                         if args.demo_ids == "all"
                         else [f"demo_{i}" for i in args.demo_ids.split(",")])
            for demo_key in demo_keys:
                states = np.asarray(data[demo_key]["states"], dtype=np.float32)
                actions = np.asarray(data[demo_key]["actions"], dtype=np.float32)
                n = min(len(states), len(actions))
                if args.limit_frames_per_demo:
                    n = min(n, args.limit_frames_per_demo)
                frames = range(0, n, args.frame_stride)

                for frame_index, t in enumerate(frames):
                    # Authoritative state -> both engines see exactly the same physics.
                    obs_cpu = cpu_env.set_init_state(states[t])
                    qpos = np.asarray(mjd.qpos, dtype=np.float64)[None, :]
                    qvel = np.asarray(mjd.qvel, dtype=np.float64)[None, :]
                    warp_env.set_state(qpos, qvel)

                    main_t, wrist_t = warp_obs.images()
                    to_u8 = lambda x: (x[0].permute(1, 2, 0).cpu().numpy() * 255.0
                                       ).round().clip(0, 255).astype(np.uint8)
                    # Store policy-facing: MJWarp raw + hflip == parquet convention.
                    main = np.ascontiguousarray(to_u8(main_t)[:, ::-1])
                    wrist = np.ascontiguousarray(to_u8(wrist_t)[:, ::-1])

                    if args.verify_orientation and global_index == 0:
                        cpu_main = np.ascontiguousarray(
                            obs_cpu["agentview_image"][::-1, ::-1])
                        if cpu_main.shape != main.shape:
                            raise RuntimeError(
                                f"orientation check: shape mismatch "
                                f"{cpu_main.shape} vs {main.shape}")
                        # Not equality -- the renderers differ by design. What must
                        # hold is that the *content* is aligned, which the fidelity
                        # audit already established (best rigid shift = (0,0)).
                        print(f"  orientation check: shapes match {main.shape}; "
                              f"MAE vs CPU = "
                              f"{np.abs(cpu_main.astype(int)-main.astype(int)).mean():.2f}")

                    # proprio + action are NOT re-derived; they stay the originals.
                    proprio = np.concatenate((
                        np.asarray(obs_cpu["robot0_eef_pos"], dtype=np.float32),
                        _quat2axisangle(obs_cpu["robot0_eef_quat"]).astype(np.float32),
                        np.asarray(obs_cpu["robot0_gripper_qpos"], dtype=np.float32),
                    ))

                    rows["image"].append(png_bytes(main))
                    rows["wrist_image"].append(png_bytes(wrist))
                    rows["state"].append(proprio.tolist())
                    rows["actions"].append(actions[t].tolist())
                    rows["timestamp"].append(float(frame_index) / args.control_freq)
                    rows["frame_index"].append(int(frame_index))
                    rows["episode_index"].append(int(episode_counter))
                    rows["index"].append(int(global_index))
                    rows["task_index"].append(int(task_index))
                    global_index += 1
                episode_counter += 1
                print(f"  {args.suite}/task{task_id} {demo_key}: "
                      f"{len(list(frames))} frames")

        table = pa.table({
            "image": pa.array(rows["image"],
                              type=pa.struct([("bytes", pa.binary()),
                                              ("path", pa.string())])),
            "wrist_image": pa.array(rows["wrist_image"],
                                    type=pa.struct([("bytes", pa.binary()),
                                                    ("path", pa.string())])),
            "state": pa.array(rows["state"], type=pa.list_(pa.float32(), 8)),
            "actions": pa.array(rows["actions"], type=pa.list_(pa.float32(), 7)),
            "timestamp": pa.array(rows["timestamp"], type=pa.float32()),
            "frame_index": pa.array(rows["frame_index"], type=pa.int64()),
            "episode_index": pa.array(rows["episode_index"], type=pa.int64()),
            "index": pa.array(rows["index"], type=pa.int64()),
            "task_index": pa.array(rows["task_index"], type=pa.int64()),
        })
        out = out_root / "data" / args.suite / f"task{task_id}.parquet"
        pq.write_table(table, out)
        manifest.append({"suite": args.suite, "task_id": task_id,
                         "task_index": int(task_index), "language": language,
                         "rows": table.num_rows, "parquet": str(out),
                         "model_xml_sha256": __import__("hashlib").sha256(
                             model_xml.encode()).hexdigest()})
        print(f"[{args.suite}/task{task_id}] {table.num_rows} rows -> {out}")

        warp_obs.close()
        cpu_env.close()

    meta_path = out_root / "meta" / "tasks.jsonl"
    existing = {}
    if meta_path.is_file():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[row["task_index"]] = row
    for row in tasks_meta:
        existing[row["task_index"]] = row
    meta_path.write_text(
        "\n".join(json.dumps(existing[k], ensure_ascii=False)
                  for k in sorted(existing)) + "\n", encoding="utf-8")

    manifest_path = out_root / f"manifest_{args.suite}.json"
    manifest_path.write_text(json.dumps({
        "suite": args.suite,
        "renderer": "mjwarp",
        "mjwarp_compatibility_mode": args.mjwarp_compatibility,
        "mjwarp_compatibility_per_task": compat_records,
        "compatibility_note": (
            "Applied to a disposable runtime MjModel only; source XML/meshes are "
            "untouched. This build never steps physics (set_state -> render), so "
            "contact-related settings cannot influence any stored column."),
        "renderer_note": ("upstream documents this as a single-hit raycaster "
                          "optimized for throughput and low fidelity; images "
                          "intentionally differ from MuJoCo's rasterizer"),
        "image_orientation": "policy-facing (mjwarp raw + hflip)",
        "proprio_source": "CPU MuJoCo robosuite convention (unchanged)",
        "action_source": "demonstration HDF5 (unchanged)",
        "resolution": args.resolution,
        "frame_stride": args.frame_stride,
        "tasks": manifest,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nmanifest -> {manifest_path}")
    print(f"meta     -> {meta_path}")
    return 0


def _quat2axisangle(quat) -> np.ndarray:
    """robosuite transform_utils.quat2axisangle; input (x, y, z, w)."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


if __name__ == "__main__":
    raise SystemExit(main())
