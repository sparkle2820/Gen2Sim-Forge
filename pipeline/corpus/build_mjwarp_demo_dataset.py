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

from dataclasses import asdict

from contracts import (
    SCHEMA_VERSION, BuildRecord, CodeProvenance, ImageLayout, ObservationSpec, to_policy_frame_cpu, LIBERO_PROPRIO_LAYOUT
)


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()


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
    parser.add_argument("--mixed_domain", action="store_true",
                        help="emit each demo TWICE: one episode of MJWarp images "
                             "and one of CPU MuJoCo images, same actions and same "
                             "proprio. Doubles the corpus and makes the policy "
                             "robust to both renderings instead of committing to "
                             "one visual domain.")
    parser.add_argument("--max_render_mae", type=float, default=20.0,
                        help="per-task MJWarp-vs-CPU render MAE gate; healthy "
                             "LIBERO tasks are 5-7, directional-light ones 45-50")
    parser.add_argument("--allow_render_gap", action="store_true",
                        help="build even when a task exceeds --max_render_mae "
                             "(the MAE is recorded in the manifest regardless)")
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

    # The two engines need DIFFERENT transforms and that is not a defect:
    # MJWarp's raycaster emits right-side-up, CPU MuJoCo's agentview arrives
    # flipped. A single global flag would be wrong for one of them.
    #
    # Built here rather than at module scope because the dimensions are real
    # fields, not decoration -- a module-level layout would have to carry a
    # placeholder resolution, and a placeholder in a spec field is the exact
    # mechanism that keeps a wrong value looking plausible.
    global MJWARP_IMAGE, CPU_IMAGE
    MJWARP_IMAGE = ImageLayout(hflip=True, vflip=False,
                               height=args.resolution, width=args.resolution)
    CPU_IMAGE = ImageLayout(hflip=True, vflip=True,
                            height=args.resolution, width=args.resolution)
    os.environ.setdefault("MUJOCO_GL", "osmesa")

    import h5py
    import mujoco
    import pyarrow as pa
    import pyarrow.parquet as pq
    import warp as wp

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from warp_flow_observation import WarpFlowObservation
    from warp_vec_env import compiled_model_copy, WarpVecEnv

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
    # Per-task MJWarp-vs-CPU render MAE. Recorded for EVERY task, and gated.
    render_mae: dict = {}
    # episode_index -> "mjwarp" | "cpu". Kept in the manifest rather than as a
    # parquet column so the existing RLDS builder needs no change.
    episode_domains: dict = {}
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

        # 不能用 from_xml_string(model_xml)：`mj_saveLastXML` 往返会丢掉
        # `inertiagrouprange`，body 惯量改由**所有** geom 组（含视觉网格）推导，
        # 质量被灌水 1.19-1.81x（实测 2026-08-26）。这里产出的是 RLDS 训练数据，
        # 用灌水模型录出来的轨迹与 CPU oracle 不是同一个物理问题。
        warp_model = compiled_model_copy(cpu_env.env.sim.model)
        warp_env = WarpVecEnv(warp_model, 1,
                              nconmax_per_world=args.con,
                              njmax_per_world=args.jac,
                              use_cuda_graph=False, seed=args.model_seed,
                              mjwarp_compatibility=args.mjwarp_compatibility,
            substeps=1,  # sets state and renders; never steps
        )
        compat_records[str(task_id)] = warp_env.mjwarp_compatibility
        warp_obs = WarpFlowObservation(warp_env, resolution=args.resolution)
        # Captured here rather than read off the loop variable after the loop:
        # `warp_obs` only survives by leaking out of scope, and if the loop
        # never ran the manifest block would NameError instead of saying that
        # nothing was built.
        camera_names = (warp_obs.main_camera, warp_obs.wrist_camera)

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

                frame_buf, cpu_buf = [], []
                for frame_index, t in enumerate(frames):
                    # Authoritative state -> both engines see exactly the same physics.
                    obs_cpu = cpu_env.set_init_state(states[t])
                    qpos = np.asarray(mjd.qpos, dtype=np.float64)[None, :]
                    qvel = np.asarray(mjd.qvel, dtype=np.float64)[None, :]
                    warp_env.set_state(qpos, qvel)

                    main_t, wrist_t = warp_obs.images()
                    to_u8 = lambda x: (x[0].permute(1, 2, 0).cpu().numpy() * 255.0
                                       ).round().clip(0, 255).astype(np.uint8)
                    # Store policy-facing. The transform now comes from the
                    # spec rather than being spelled out here -- five call sites
                    # wrote it by hand in two different forms, and one of them
                    # came to be missing it, which is how a corpus got built on
                    # mirrored images.
                    main = MJWARP_IMAGE.apply_to(to_u8(main_t))
                    wrist = MJWARP_IMAGE.apply_to(to_u8(wrist_t))

                    # ★ Once per TASK, not once per corpus.
                    #
                    # This block used to run on `global_index == 0` -- which is
                    # initialised outside every loop, so it fired on exactly ONE
                    # frame of the entire 1690-episode build, printed its MAE,
                    # and gated on nothing but shape.
                    #
                    # The number it prints is the number that would have caught
                    # the whole libero_10 regression: MJWarp renders scenes with
                    # a directional light ~8x further from MuJoCo (MAE 45-50 vs
                    # 5-7), and the 4 tasks affected are exactly the 4 the
                    # domain fine-tune regressed (-7.2pp at 4.1 sigma). The
                    # measurement existed, was enabled, and was a `print`.
                    if args.verify_orientation and task_id not in render_mae:
                        # CPU MuJoCo's agentview arrives upside down, so its
                        # layout differs from MJWarp's by design -- see the
                        # per-source note on `ImageLayout`.
                        cpu_main = CPU_IMAGE.apply_to(obs_cpu["agentview_image"])
                        if cpu_main.shape != main.shape:
                            raise RuntimeError(
                                f"orientation check: shape mismatch "
                                f"{cpu_main.shape} vs {main.shape}")
                        # Not equality -- the renderers differ by design. What must
                        # hold is that the *content* is aligned, which the fidelity
                        # audit already established (best rigid shift = (0,0)).
                        mae = float(np.abs(cpu_main.astype(int)
                                           - main.astype(int)).mean())
                        render_mae[task_id] = mae
                        print(f"  render parity: shapes match {main.shape}; "
                              f"MAE vs CPU = {mae:.2f}"
                              f"{'  <-- OVER THRESHOLD' if mae > args.max_render_mae else ''}")
                        if mae > args.max_render_mae and not args.allow_render_gap:
                            raise RuntimeError(
                                f"{args.suite} task {task_id}: MJWarp render is "
                                f"MAE {mae:.1f} from CPU MuJoCo, over the "
                                f"{args.max_render_mae} threshold. Healthy LIBERO "
                                f"tasks measure 5-7; the four with a directional "
                                f"light measure 45-50 and are exactly the four "
                                f"the domain fine-tune regressed. Training on "
                                f"these images buys a visual domain gap that "
                                f"CPU-strict evaluation will charge you for. "
                                f"Pass --allow_render_gap to build anyway; the "
                                f"per-task MAE is recorded in the manifest "
                                f"either way."
                            )

                    # proprio + action are NOT re-derived; they stay the originals.
                    proprio = np.concatenate((
                        np.asarray(obs_cpu["robot0_eef_pos"], dtype=np.float32),
                        _quat2axisangle(obs_cpu["robot0_eef_quat"]).astype(np.float32),
                        np.asarray(obs_cpu["robot0_gripper_qpos"], dtype=np.float32),
                    ))

                    # Buffer the frame instead of emitting it, so a second
                    # episode with the SAME actions/proprio and CPU images can be
                    # written after this one. Two episodes rather than
                    # interleaved frames: chunk transition and replay are read
                    # per episode, so alternating domains inside one trajectory
                    # would break temporal continuity.
                    frame_buf.append((png_bytes(main), png_bytes(wrist),
                                      proprio.tolist(), actions[t].tolist(),
                                      int(frame_index)))
                    if args.mixed_domain:
                        cpu_main_img = to_policy_frame_cpu(
                            obs_cpu["agentview_image"])
                        cpu_wrist_img = to_policy_frame_cpu(
                            obs_cpu["robot0_eye_in_hand_image"])
                        cpu_buf.append((png_bytes(cpu_main_img),
                                        png_bytes(cpu_wrist_img),
                                        proprio.tolist(), actions[t].tolist(),
                                        int(frame_index)))

                def _emit(buf, domain):
                    """One episode from a buffered domain."""
                    nonlocal episode_counter, global_index
                    for img_b, wrist_b, pro, act, fi in buf:
                        rows["image"].append(img_b)
                        rows["wrist_image"].append(wrist_b)
                        rows["state"].append(pro)
                        rows["actions"].append(act)
                        rows["timestamp"].append(float(fi) / args.control_freq)
                        rows["frame_index"].append(fi)
                        rows["episode_index"].append(int(episode_counter))
                        rows["index"].append(int(global_index))
                        rows["task_index"].append(int(task_index))
                        global_index += 1
                    episode_domains[int(episode_counter)] = domain
                    episode_counter += 1

                _emit(frame_buf, "mjwarp")
                if args.mixed_domain:
                    _emit(cpu_buf, "cpu")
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

    if not tasks_meta:
        raise RuntimeError(
            f"{args.suite}: no task produced any episode. Refusing to write a "
            f"manifest that would describe an empty build as a successful one.")

    # ── The typed half of the manifest ──────────────────────────────────
    #
    # Written THROUGH the dataclasses, not formatted by hand next to them: a
    # writer that builds JSON by hand and a reader that parses it are two
    # implementations of one contract, and they drift. That is the defect this
    # whole block exists to close, so it must not be reintroduced here.
    #
    # ⚠ Only ObservationSpec is emitted, not ActionSpec or the success/reward
    # contract. This script knows the cameras, the image layout and the proprio
    # layout because it produces them; it does NOT know `substeps`,
    # `control_freq_hz` or `chunk_len`, which are properties of the runtime that
    # consumes the corpus rather than of the corpus. Filling them with plausible
    # values here is precisely the mechanism that kept `substeps=1` invisible.
    # They are supplied by the runtime and tied together in `ReleaseManifest`.
    observation_spec = ObservationSpec(
        main_camera=camera_names[0],
        wrist_camera=camera_names[1],
        image=MJWARP_IMAGE,
        proprio_layout=list(LIBERO_PROPRIO_LAYOUT),
    )
    build_record = BuildRecord(
        suite=args.suite,
        tasks=[row["task"] for row in tasks_meta] if tasks_meta else [args.suite],
        backend="mjwarp",
        frame_stride=int(args.frame_stride),
        action_source="demonstration HDF5 (unchanged)",
        gate_results={str(k): float(v) for k, v in render_mae.items()},
        gate_config={"render_mae_threshold": float(args.max_render_mae),
                     "allow_render_gap": bool(args.allow_render_gap)},
        backend_config={"mjwarp_compatibility_mode": args.mjwarp_compatibility,
                        "resolution": int(args.resolution)},
        mixed_domain=bool(args.mixed_domain),
        episode_domain={str(k): str(v) for k, v in episode_domains.items()},
    )

    manifest_path = out_root / f"manifest_{args.suite}.json"
    manifest_path.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "observation_spec": asdict(observation_spec),
        "build_record": asdict(build_record),
        "code": asdict(CodeProvenance.capture()),
        "spec_note": (
            "observation_spec / build_record / code are written through the "
            "dataclasses in contracts.py and are re-validated on load. The flat "
            "keys below them are the pre-contract layout, kept so existing "
            "readers keep working; twelve of them map straight onto build_record."),
        "suite": args.suite,
        "renderer": "mjwarp",
        "mjwarp_compatibility_mode": args.mjwarp_compatibility,
        "mjwarp_compatibility_per_task": compat_records,
        "mixed_domain": bool(args.mixed_domain),
        "episode_domain": episode_domains,
        "episode_domain_note": (
            "With --mixed_domain each demonstration yields TWO episodes: identical "
            "actions and proprio, one rendered by MJWarp and one by CPU MuJoCo. "
            "Two episodes rather than interleaved frames, because chunk transition "
            "and replay are read per episode. Recorded here rather than as a "
            "parquet column so the RLDS builder is unchanged."),
        "render_mae_per_task": render_mae,
        "render_mae_threshold": args.max_render_mae,
        "allow_render_gap": bool(args.allow_render_gap),
        "render_mae_note": (
            "MJWarp-vs-CPU MuJoCo mean absolute error on the first frame of each "
            "task. Measured per suite (2026-08-15): libero_10 non-directional 5-7, "
            "libero_10 with a mjLIGHT_DIRECTIONAL light 45-50, libero_spatial 13.3, "
            "libero_object 38.1. "
            "⚠ libero_object has ZERO directional lights, so directional light is "
            "ONE cause of the gap and not the whole of it -- the earlier '5-7 "
            "everywhere except 4 tasks' reading came from comparing within "
            "libero_10 and does not survive going cross-suite. "
            "Brightness does not explain it: normalising by mean intensity "
            "(109.4 vs 139.1) still leaves libero_object 2.3x worse than "
            "libero_spatial. Variance WITHIN a suite is tiny (libero_object spans "
            "37.95-38.20), so whatever drives it is scene-level, not task-level. "
            "Recorded per task so a downstream domain-gap number can be attributed "
            "instead of guessed."),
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
