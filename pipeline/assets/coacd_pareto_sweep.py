#!/usr/bin/env python3
"""Resumable CoACD parameter sweep with explicit MJWarp acceptance gates.

This is an experiment harness only. It never edits LIBERO assets or the engine,
and every candidate gets a unique immutable output directory. Generation runs
under a low-priority CPU affinity; dynamic checks are serialized on a selected
GPU and stop before a protected milestone evaluation can claim that GPU.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def slug(config: dict) -> str:
    return (
        f"t{config['threshold']:.5f}_h{config['hulls']}_d{config['depth']}"
        f"_n{config['nodes']}_i{config['iterations']}_p{int(config['pca'])}"
        f"_pr{config['prep_resolution']}_r{config['resolution']}"
        f"_v{config['max_vertex']}_s{config['seed']}"
    )


def default_plan(include_experimental: bool) -> list[dict]:
    """Build a broad but structured matrix around the current 15-hull point."""
    plan: list[dict] = []
    seen: set[str] = set()

    def add(**kwargs) -> None:
        config = {
            "threshold": 0.071570370225,
            "hulls": 15,
            "depth": 5,
            "nodes": 40,
            "iterations": 250,
            "pca": True,
            "prep_resolution": 50,
            "resolution": 2000,
            "max_vertex": 64,
            "seed": 0,
        }
        config.update(kwargs)
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            config["slug"] = slug(config)
            plan.append(config)

    # First establish the cap frontier at the accepted normalized threshold.
    for hulls in range(10, 21):
        add(hulls=hulls)

    # Threshold changes alter the cut topology even when the hull cap is active.
    for threshold in (0.04, 0.05, 0.06, 0.085, 0.10, 0.12):
        for hulls in (12, 14, 15, 16, 18):
            add(threshold=threshold, hulls=hulls)

    # Convex vertex caps are a direct collision-cost knob.
    for max_vertex in (24, 32, 48, 96):
        for hulls in (12, 14, 15, 16):
            add(hulls=hulls, max_vertex=max_vertex)

    # Search budget and depth: keep the documented node range in the main set.
    for depth, nodes, iterations in (
        (4, 30, 250),
        (5, 30, 500),
        (6, 40, 500),
        (7, 40, 1000),
    ):
        for hulls in (12, 14, 15, 16):
            add(hulls=hulls, depth=depth, nodes=nodes, iterations=iterations)

    # The mesh is non-manifold, so preprocessing and Hausdorff sampling deserve
    # independent checks rather than being silently held at the defaults.
    for prep_resolution in (30, 70, 100):
        for hulls in (14, 15):
            add(hulls=hulls, prep_resolution=prep_resolution)
    for resolution in (5000, 10000):
        for hulls in (14, 15):
            add(hulls=hulls, resolution=resolution)

    # PCA is expected to be recovered by upstream CoACD; retain an explicit off
    # comparison for the same geometry/search budget.
    for hulls in (12, 14, 15, 16):
        add(hulls=hulls, pca=False)

    # Stochastic seeds can produce a different Pareto point at the same budget.
    for seed in (1, 2, 3, 7):
        add(hulls=15, seed=seed)

    if include_experimental:
        # The upstream README documents 10--40 nodes. Keep 50 in a separately
        # labelled opt-in group because it was explicitly requested as an
        # experiment, not as a portable default.
        for depth, iterations in ((5, 250), (6, 500), (7, 1000)):
            for hulls in (12, 14, 15, 16):
                add(
                    hulls=hulls,
                    depth=depth,
                    nodes=50,
                    iterations=iterations,
                )
    return plan


def expanded_plan() -> list[dict]:
    """Structured high-budget search; values above 40 nodes stay experimental."""
    plan: list[dict] = []
    seen: set[str] = set()

    def add(**updates) -> None:
        config = {
            "threshold": 0.071570370225,
            "hulls": 15,
            "depth": 5,
            "nodes": 40,
            "iterations": 250,
            "pca": True,
            "prep_resolution": 50,
            "resolution": 2000,
            "max_vertex": 64,
            "seed": 0,
        }
        config.update(updates)
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            config["slug"] = slug(config)
            plan.append(config)

    for hulls in range(10, 21):
        add(hulls=hulls)
    for threshold in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20):
        for hulls in (10, 12, 15, 18, 20):
            add(threshold=threshold, hulls=hulls)
    for max_vertex in (16, 24, 32, 48, 96, 128):
        for hulls in (10, 15, 20):
            add(max_vertex=max_vertex, hulls=hulls)
    # Keep the public expanded profile inside the agreed stable MCTS envelope.
    # Larger node/depth budgets remain possible only through an explicit custom
    # plan, so an unattended sweep cannot silently change the experiment class.
    for depth, nodes, iterations in ((5, 50, 250),):
        for hulls in (10, 15, 20):
            add(depth=depth, nodes=nodes, iterations=iterations, hulls=hulls)
    for hulls in (10, 15, 20):
        add(hulls=hulls, pca=False)
    for prep_resolution, resolution in ((30, 2000), (70, 5000), (100, 10000)):
        add(prep_resolution=prep_resolution, resolution=resolution)
    for seed in (1, 2, 3):
        for hulls in (10, 15, 20):
            add(seed=seed, hulls=hulls)
    return plan


def load_plan(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_plan = payload.get("plan") if isinstance(payload, dict) else payload
    if not isinstance(raw_plan, list) or not raw_plan:
        raise ValueError(f"custom plan must contain a non-empty list: {path}")
    defaults = {
        "threshold": 0.071570370225,
        "hulls": 15,
        "depth": 5,
        "nodes": 40,
        "iterations": 250,
        "pca": True,
        "prep_resolution": 50,
        "resolution": 2000,
        "max_vertex": 64,
        "seed": 0,
    }
    plan = []
    seen = set()
    for index, raw in enumerate(raw_plan):
        if not isinstance(raw, dict):
            raise ValueError(f"custom plan item {index} is not an object")
        unknown = set(raw) - set(defaults) - {"slug"}
        if unknown:
            raise ValueError(f"custom plan item {index} has unknown keys: {sorted(unknown)}")
        config = {**defaults, **{key: value for key, value in raw.items() if key != "slug"}}
        if (
            not 0.005 <= float(config["threshold"]) <= 1.0
            or int(config["hulls"]) < 1
            or not 2 <= int(config["depth"]) <= 7
            or int(config["nodes"]) < 10
            or not 60 <= int(config["iterations"]) <= 2000
            or not 20 <= int(config["prep_resolution"]) <= 100
            or not 1000 <= int(config["resolution"]) <= 10000
            or int(config["max_vertex"]) < 4
            or int(config["seed"]) < 0
        ):
            raise ValueError(f"custom plan item {index} has invalid values: {config}")
        config["pca"] = bool(config["pca"])
        config["slug"] = slug(config)
        key = json.dumps(config, sort_keys=True)
        if key in seen:
            raise ValueError(f"custom plan contains duplicate item: {config['slug']}")
        seen.add(key)
        plan.append(config)
    return plan


def run_logged(
    command: list[str],
    log_path: Path,
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(f"# started {utc_now()}\n# command: {command!r}\n")
        stream.flush()
        process = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        stream.write(f"# exited {process.returncode} at {utc_now()}\n")
    return process.returncode


def generation_command(args: argparse.Namespace, config: dict, output: Path) -> list[str]:
    command: list[str] = []
    if args.cpu_affinity:
        command += ["taskset", "-c", args.cpu_affinity]
    command += ["nice", "-n", str(args.nice)]
    if shutil.which("ionice"):
        command = ["ionice", "-c", "3"] + command
    command += [
        args.asset_python,
        str(args.repo_root / "scripts" / "coacd_asset_pipeline.py"),
        "--input",
        str(args.input),
        "--output-root",
        str(output),
        "--scale",
        *(str(value) for value in args.scale),
        "--threshold",
        str(config["threshold"]),
        "--max-convex-hull",
        str(config["hulls"]),
        "--mcts-max-depth",
        str(config["depth"]),
        "--mcts-nodes",
        str(config["nodes"]),
        "--mcts-iterations",
        str(config["iterations"]),
        "--preprocess-resolution",
        str(config["prep_resolution"]),
        "--resolution",
        str(config["resolution"]),
        "--decimate",
        "--max-ch-vertex",
        str(config["max_vertex"]),
        "--seed",
        str(config["seed"]),
    ]
    if config["pca"]:
        command.append("--pca")
    if config["nodes"] > 40:
        command.append("--allow-experimental-mcts-nodes")
    return command


def generation_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": str(args.omp_threads),
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_WAIT_POLICY": "PASSIVE",
        }
    )
    return env


def static_metrics(output: Path, generation_log: Path, config: dict) -> dict:
    index = json.loads((output / "index.json").read_text(encoding="utf-8"))
    records = index.get("assets", [])
    if len(records) != 1:
        raise ValueError(f"expected one asset in {output}/index.json")
    record = records[0]
    bounds = [part["bounds"] for part in record.get("parts", [])]
    if not bounds:
        raise ValueError(f"asset has no convex parts: {output}")
    minimum = [min(bound[0][axis] for bound in bounds) for axis in range(3)]
    maximum = [max(bound[1][axis] for bound in bounds) for axis in range(3)]
    log_text = generation_log.read_text(encoding="utf-8", errors="replace")
    concavities = [
        float(value)
        for value in re.findall(
            r"Max concavity\s+([0-9.eE+-]+)", log_text, flags=re.IGNORECASE
        )
    ]
    observed = max(concavities) if concavities else None
    return {
        "created_at_utc": utc_now(),
        "config": config,
        "artifact": str(output),
        "index_sha256": sha256_file(output / "index.json"),
        "asset": record.get("asset"),
        "part_count": int(record.get("part_count", 0)),
        "total_faces": int(record.get("output_faces", 0)),
        "total_vertices": int(record.get("output_vertices", 0)),
        "max_part_vertices": max(int(part["vertices"]) for part in record["parts"]),
        "bounds_min": minimum,
        "bounds_max": maximum,
        "extents": [maximum[axis] - minimum[axis] for axis in range(3)],
        "generation_seconds": float(record.get("elapsed_seconds", 0.0)),
        "configured_normalized_threshold": float(config["threshold"]),
        "real_metric": False,
        "coacd_next_merge_concavity_warning": observed,
        "generation_log": str(generation_log),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_fingerprint(static: dict) -> str:
    """Hash the actual convex-part contents, independent of sweep parameters."""
    index_path = Path(static["artifact"]) / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assets = index.get("assets", [])
    if len(assets) != 1:
        raise ValueError(f"expected one asset in {index_path}")
    part_hashes = [part.get("sha256") for part in assets[0].get("parts", [])]
    if not part_hashes or any(not value for value in part_hashes):
        raise ValueError(f"convex part hashes are missing in {index_path}")
    part_hashes.sort()
    payload = json.dumps(part_hashes, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def generate(args: argparse.Namespace, plan: list[dict]) -> None:
    root = args.artifact_root
    for number, config in enumerate(plan, start=1):
        name = config["slug"]
        output = root / "coacd" / name
        generation_log = root / "logs" / f"{name}.generate.log"
        static_path = root / "static" / f"{name}.json"
        if static_path.is_file() and (output / "index.json").is_file():
            print(f"[{number}/{len(plan)}] static exists: {name}", flush=True)
            continue
        if output.exists() and not (output / "index.json").is_file():
            print(f"[{number}/{len(plan)}] refusing partial output: {output}", flush=True)
            continue
        print(f"[{number}/{len(plan)}] generating {name}", flush=True)
        code = run_logged(
            generation_command(args, config, output),
            generation_log,
            cwd=args.repo_root,
            env=generation_env(args),
        )
        if code:
            atomic_json(
                root / "status" / f"{name}.json",
                {"state": "generation_failed", "returncode": code, "log": str(generation_log)},
            )
            print(f"  generation failed code={code}", flush=True)
            continue
        try:
            metrics = static_metrics(output, generation_log, config)
            atomic_json(static_path, metrics)
            print(
                f"  parts={metrics['part_count']} faces={metrics['total_faces']} "
                f"next_merge_warning={metrics['coacd_next_merge_concavity_warning']} "
                f"elapsed={metrics['generation_seconds']:.1f}s",
                flush=True,
            )
        except Exception as exc:
            atomic_json(
                root / "status" / f"{name}.json",
                {"state": "static_failed", "error": repr(exc), "log": str(generation_log)},
            )
            print(f"  static metrics failed: {exc}", flush=True)


def compute_pids(gpu: int) -> list[str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip().isdigit()]


def guard_gpu(args: argparse.Namespace) -> None:
    if args.checkpoint_guard and args.checkpoint_guard.exists():
        raise RuntimeError(
            f"protected checkpoint appeared; pausing GPU sweep: {args.checkpoint_guard}"
        )
    while True:
        pids = compute_pids(args.gpu)
        if not pids:
            return
        print(f"GPU {args.gpu} busy with {pids}; waiting", flush=True)
        time.sleep(args.gpu_poll_seconds)


def translation_candidates(static: dict, args: argparse.Namespace) -> list[tuple[float, float, float]]:
    minimum_z = float(static["bounds_min"][2])
    exact = args.target_support_z - minimum_z
    values = [
        args.anchor_translation_z,
        exact,
        0.5 * (args.anchor_translation_z + exact),
        exact - args.translation_radius,
        exact + args.translation_radius,
    ]
    unique: list[tuple[float, float, float]] = []
    for value in values:
        candidate = (0.0, 0.0, round(float(value), 9))
        if candidate not in unique:
            unique.append(candidate)
    return unique


def _collision_only_model(
    mjcf_path: Path, collision_group: int, supported_types: set[int]
):
    """Compile primitive collision geoms without loading unrelated visual assets."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    for geom in list(spec.geoms):
        if (
            int(geom.group) != collision_group
            or not (int(geom.contype) or int(geom.conaffinity))
            or int(geom.type) not in supported_types
        ):
            spec.delete(geom)

    # MuJoCo loads declared assets even when no remaining geom references them.
    # They are irrelevant to primitive support alignment and may be intentionally
    # absent from standalone LIBERO object XMLs that are normally composed by
    # robosuite before compilation.
    for collection_name in ("materials", "textures", "meshes", "hfields", "skins"):
        for asset in list(getattr(spec, collection_name)):
            spec.delete(asset)
    return spec.compile()


def collision_support_z(mjcf_path: Path, body_name: str, collision_group: int) -> float:
    """Return the lowest body-local Z of supported primitive collision geoms."""
    import mujoco
    import numpy as np

    supported_types = {
        int(mujoco.mjtGeom.mjGEOM_BOX),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
    }
    try:
        model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    except ValueError as exc:
        print(
            "full MJCF compile failed while measuring collision support; "
            f"retrying without unrelated visual assets: {exc}",
            file=sys.stderr,
        )
        model = _collision_only_model(mjcf_path, collision_group, supported_types)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"body {body_name!r} not found in {mjcf_path}")
    minima: list[float] = []
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) != body_id:
            continue
        if int(model.geom_group[geom_id]) != collision_group:
            continue
        if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            continue
        geom_type = int(model.geom_type[geom_id])
        position = np.asarray(model.geom_pos[geom_id], dtype=np.float64)
        size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
        matrix = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(matrix, model.geom_quat[geom_id])
        rotation = matrix.reshape(3, 3)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent_z = float(np.dot(np.abs(rotation[2]), size[:3]))
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent_z = float(size[0])
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent_z = float(size[0] + size[1] * abs(rotation[2, 2]))
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            radial = size[0] * float(np.linalg.norm(rotation[2, :2]))
            extent_z = float(radial + size[1] * abs(rotation[2, 2]))
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            extent_z = float(np.linalg.norm(rotation[2] * size[:3]))
        elif geom_type not in supported_types:
            raise ValueError(
                f"automatic support alignment does not support geom type "
                f"{geom_type} on body {body_name!r}"
            )
        minima.append(float(position[2]) - extent_z)
    if not minima:
        raise ValueError(
            f"body {body_name!r} has no enabled group-{collision_group} collision geoms"
        )
    return min(minima)


def parse_expert(text: str) -> dict:
    matches = re.findall(
        r"CPU LIBERO _check_success worlds:\s*(\d+)\s*/\s*(\d+)", text
    )
    if not matches:
        return {"success_worlds": None, "world_trials": None, "graph_captured": False}
    success, trials = (int(value) for value in matches[-1])
    return {
        "success_worlds": success,
        "world_trials": trials,
        "graph_captured": bool(re.search(r"graph_captured=True", text)),
    }


def expert_record_passes(record: dict, minimum_rate: float) -> bool:
    successes = record.get("success_worlds")
    trials = record.get("world_trials")
    return bool(trials and successes is not None and successes / trials >= minimum_rate)


def parse_bench(text: str) -> float | None:
    rates: list[float] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0].isdigit() and "env-steps/s" not in line:
            try:
                rates.append(float(fields[2].replace(",", "")))
            except ValueError:
                pass
    return rates[-1] if rates else None


def run_graph_gate(
    args: argparse.Namespace,
    *,
    name: str,
    output: Path,
    body_args: list[str],
    translation: list[float],
    env: dict[str, str],
    log_label: str,
) -> dict:
    graph_log = args.artifact_root / "dynamic_logs" / f"{name}.{log_label}.log"
    graph_command = [
        args.runtime_python,
        str(args.repo_root / "scripts" / "test_warp_torque_osc_graph.py"),
        "--suite",
        args.suite,
        "--task_id",
        str(args.task_id),
        "--device",
        "cuda",
        "--coacd_output",
        str(output),
        "--coacd_bodies",
        *body_args,
        "--coacd_translation",
        *(str(value) for value in translation),
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]
    graph_code = run_logged(graph_command, graph_log, cwd=args.repo_root, env=env)
    graph_text = graph_log.read_text(encoding="utf-8", errors="replace")
    return {
        "returncode": graph_code,
        "pass": graph_code == 0 and "equivalence PASS" in graph_text,
        "log": str(graph_log),
    }


def run_benchmark_translation(
    args: argparse.Namespace,
    *,
    name: str,
    output: Path,
    body_args: list[str],
    record: dict,
    env: dict[str, str],
    log_label: str,
) -> dict:
    bench_log = args.artifact_root / "dynamic_logs" / f"{name}.{log_label}.log"
    guard_gpu(args)
    command = [
        args.runtime_python,
        str(args.repo_root / "scripts" / "warp_vec_bench.py"),
        "--suite",
        args.suite,
        "--task_id",
        str(args.task_id),
        "--worlds",
        str(args.bench_worlds),
        "--steps",
        str(args.bench_steps),
        "--repeats",
        str(args.bench_repeats),
        "--con",
        str(args.con),
        "--jac",
        str(args.jac),
        "--coacd_output",
        str(output),
        "--coacd_bodies",
        *body_args,
        "--coacd_translation",
        *(str(value) for value in record["translation"]),
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]
    code = run_logged(command, bench_log, cwd=args.repo_root, env=env)
    text = bench_log.read_text(encoding="utf-8", errors="replace")
    record.update(
        {
            "bench_returncode": code,
            "bench_env_steps_per_second": parse_bench(text),
            "bench_log": str(bench_log),
        }
    )
    return record


def repair_best_translation(
    args: argparse.Namespace, result: dict, dynamic_path: Path
) -> dict:
    successful = [
        record
        for record in result.get("translations", [])
        if expert_record_passes(record, args.min_world_success_rate)
    ]
    if not successful:
        return result
    successful.sort(
        key=lambda record: (-record["success_worlds"], record["translation"])
    )
    best_success = successful[0]["success_worlds"]
    best_records = [
        record for record in successful if record["success_worlds"] == best_success
    ]
    if any(
        record.get("bench_returncode") == 0
        and record.get("bench_env_steps_per_second") is not None
        for record in best_records
    ) and result.get("selected_translation_success_worlds") == best_success:
        return result

    output = Path(result["artifact"])
    body_args = list(args.bodies)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "MUJOCO_GL": "egl",
        "PYTHONPATH": (
            f"{args.repo_root / 'scripts'}:{args.repo_root / 'LIBERO'}:"
            f"{os.environ.get('PYTHONPATH', '')}"
        ),
    }
    chosen = best_records[0]
    run_benchmark_translation(
        args,
        name=result["config"]["slug"],
        output=output,
        body_args=body_args,
        record=chosen,
        env=env,
        log_label="bench_best_translation_repair",
    )
    history = list(result.get("graph_history", []))
    if result.get("graph"):
        history.append(result["graph"])
    graph = run_graph_gate(
        args,
        name=result["config"]["slug"],
        output=output,
        body_args=body_args,
        translation=chosen["translation"],
        env=env,
        log_label="graph_best_translation_repair",
    )
    result.update(
        {
            "graph_history": history,
            "graph": graph,
            "selected_translation": chosen["translation"],
            "selected_translation_success_worlds": chosen["success_worlds"],
            "translation_selection": "maximum_expert_success_then_plan_order",
            "eligible": bool(
                graph["pass"]
                and chosen.get("bench_returncode") == 0
                and chosen.get("bench_env_steps_per_second") is not None
            ),
            "updated_at_utc": utc_now(),
        }
    )
    atomic_json(dynamic_path, result)
    return result


def repair_graph_gate(
    args: argparse.Namespace, result: dict, dynamic_path: Path
) -> dict:
    successful = [
        record
        for record in result.get("translations", [])
        if expert_record_passes(record, args.min_world_success_rate)
    ]
    if not successful or result.get("graph", {}).get("pass"):
        return result

    guard_gpu(args)
    history = list(result.get("graph_history", []))
    previous = result.get("graph")
    if previous:
        history.append(previous)
    graph_record = run_graph_gate(
        args,
        name=result["config"]["slug"],
        output=Path(result["artifact"]),
        body_args=list(args.bodies),
        translation=successful[0]["translation"],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_GL": "egl",
            "PYTHONPATH": (
                f"{args.repo_root / 'scripts'}:{args.repo_root / 'LIBERO'}:"
                f"{os.environ.get('PYTHONPATH', '')}"
            ),
        },
        log_label=f"graph_repair{len(history)}",
    )
    result["graph_history"] = history
    result["graph"] = graph_record
    result["eligible"] = bool(
        graph_record["pass"]
        and any(
            record.get("bench_env_steps_per_second") is not None
            and record.get("bench_returncode") == 0
            for record in successful
        )
    )
    result["updated_at_utc"] = utc_now()
    atomic_json(dynamic_path, result)
    return result


def evaluate_one(args: argparse.Namespace, static: dict) -> dict:
    name = static["config"]["slug"]
    root = args.artifact_root
    dynamic_path = root / "dynamic" / f"{name}.json"
    if dynamic_path.is_file():
        result = json.loads(dynamic_path.read_text(encoding="utf-8"))
        if args.repair_best_translations:
            return repair_best_translation(args, result, dynamic_path)
        if args.repair_graph_gates:
            return repair_graph_gate(args, result, dynamic_path)
        if args.requalify_cached:
            successful = [
                record
                for record in result.get("translations", [])
                if expert_record_passes(record, args.min_world_success_rate)
            ]
            has_bench = any(
                record.get("bench_returncode") == 0
                and record.get("bench_env_steps_per_second") is not None
                for record in successful
            )
            has_graph = bool(result.get("graph", {}).get("pass"))
            if successful and not (has_bench and has_graph):
                timestamp = dt.datetime.now(dt.timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%fZ"
                )
                history = root / "dynamic_history" / name / timestamp
                history.mkdir(parents=True, exist_ok=False)
                os.replace(dynamic_path, history / "dynamic.json")
                atomic_json(
                    history / "provenance.json",
                    {
                        "archived_at_utc": utc_now(),
                        "reason": (
                            "cached expert result meets the current success gate but "
                            "lacks a passing benchmark/Graph pair; preserved before "
                            "full requalification"
                        ),
                        "current_min_world_success_rate": args.min_world_success_rate,
                    },
                )
            else:
                return result
        else:
            return result
    output = Path(static["artifact"])
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_GL": "egl",
            "PYTHONPATH": f"{args.repo_root / 'scripts'}:{args.repo_root / 'LIBERO'}:{env.get('PYTHONPATH', '')}",
        }
    )
    body_args = list(args.bodies)
    base = [
        args.runtime_python,
        str(args.repo_root / "scripts" / "test_warp_torque_osc_libero.py"),
        "--suite",
        args.suite,
        "--task_id",
        str(args.task_id),
        "--demo_ids",
        args.demo_ids,
        "--device",
        "cuda",
        "--worlds",
        str(args.worlds),
        "--con",
        str(args.con),
        "--jac",
        str(args.jac),
        "--cuda_graph",
        "--min_world_success_rate",
        str(args.min_world_success_rate),
        "--skip_reward",
        "--diagnose_failures",
        "--coacd_output",
        str(output),
        "--coacd_bodies",
        *body_args,
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]
    if args.require_all:
        base.append("--require_all")
    translations = translation_candidates(static, args)
    translation_results: list[dict] = []
    for index, translation in enumerate(translations):
        guard_gpu(args)
        log_path = root / "dynamic_logs" / f"{name}.expert_t{index}.log"
        command = base + ["--coacd_translation", *(str(value) for value in translation)]
        code = run_logged(command, log_path, cwd=args.repo_root, env=env)
        text = log_path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_expert(text)
        record = {
            "translation": list(translation),
            "returncode": code,
            "log": str(log_path),
            **parsed,
            "bench_env_steps_per_second": None,
            "bench_log": None,
        }
        translation_results.append(record)
    graph_pass = False
    graph_record: dict = {}
    successful = [
        record
        for record in translation_results
        if expert_record_passes(record, args.min_world_success_rate)
    ]
    successful.sort(
        key=lambda record: (-record["success_worlds"], record["translation"])
    )
    for bench_index, record in enumerate(successful[: args.max_bench_translations]):
        run_benchmark_translation(
            args,
            name=name,
            output=output,
            body_args=body_args,
            record=record,
            env=env,
            log_label=f"bench_best{bench_index}",
        )
    if successful:
        guard_gpu(args)
        graph_record = run_graph_gate(
            args,
            name=name,
            output=output,
            body_args=body_args,
            translation=successful[0]["translation"],
            env=env,
            log_label="graph",
        )
        graph_pass = graph_record["pass"]
    result = {
        "created_at_utc": utc_now(),
        "config": static["config"],
        "artifact": static["artifact"],
        "index_sha256": static["index_sha256"],
        "geometry_fingerprint": geometry_fingerprint(static),
        "static": static,
        "minimum_world_success_rate": args.min_world_success_rate,
        "mjwarp_compatibility": args.mjwarp_compatibility,
        "translations": translation_results,
        "selected_translation": successful[0]["translation"] if successful else None,
        "selected_translation_success_worlds": (
            successful[0]["success_worlds"] if successful else None
        ),
        "translation_selection": "maximum_expert_success_then_plan_order",
        "graph": graph_record,
        "eligible": bool(
            graph_pass
            and any(
                record.get("bench_env_steps_per_second") is not None
                and record.get("bench_returncode") == 0
                for record in successful
            )
        ),
    }
    atomic_json(dynamic_path, result)
    return result


def evaluate(args: argparse.Namespace) -> None:
    static_paths = sorted((args.artifact_root / "static").glob("*.json"))
    requested = set(args.evaluate_slugs or [])
    if args.evaluate_selection is not None:
        selection = json.loads(args.evaluate_selection.read_text(encoding="utf-8"))
        requested.update(selection.get("dynamic_selection_slugs", []))
    if requested:
        available = {path.stem for path in static_paths}
        missing = requested - available
        if missing:
            raise ValueError(f"requested slugs not found in static artifacts: {sorted(missing)}")
        static_paths = [path for path in static_paths if path.stem in requested]
    geometry_representatives: dict[str, str] = {}
    for number, path in enumerate(static_paths, start=1):
        static = json.loads(path.read_text(encoding="utf-8"))
        name = static["config"]["slug"]
        print(f"[{number}/{len(static_paths)}] evaluating {name}", flush=True)
        try:
            fingerprint = geometry_fingerprint(static)
            representative = geometry_representatives.get(fingerprint)
            if representative is not None:
                dynamic_path = args.artifact_root / "dynamic" / f"{name}.json"
                if not dynamic_path.is_file():
                    atomic_json(
                        dynamic_path,
                        {
                            "created_at_utc": utc_now(),
                            "config": static["config"],
                            "artifact": static["artifact"],
                            "index_sha256": static["index_sha256"],
                            "geometry_fingerprint": fingerprint,
                            "duplicate_geometry_of": representative,
                            "static": static,
                            "minimum_world_success_rate": args.min_world_success_rate,
                            "mjwarp_compatibility": args.mjwarp_compatibility,
                            "translations": [],
                            "selected_translation": None,
                            "selected_translation_success_worlds": None,
                            "translation_selection": "not_run_exact_geometry_duplicate",
                            "graph": {},
                            "eligible": False,
                        },
                    )
                print(
                    f"  duplicate geometry of {representative}; dynamic checks skipped",
                    flush=True,
                )
                continue
            geometry_representatives[fingerprint] = name
            result = evaluate_one(args, static)
            best = max(
                (
                    item.get("bench_env_steps_per_second")
                    for item in result["translations"]
                    if item.get("bench_env_steps_per_second") is not None
                ),
                default=None,
            )
            print(
                f"  eligible={result['eligible']} best_rate={best} "
                f"graph={result.get('graph', {}).get('pass', False)}",
                flush=True,
            )
        except RuntimeError as exc:
            atomic_json(
                args.artifact_root / "status" / f"{name}.json",
                {"state": "paused", "reason": str(exc), "at": utc_now()},
            )
            print(str(exc), flush=True)
            return
        except Exception as exc:
            atomic_json(
                args.artifact_root / "status" / f"{name}.json",
                {"state": "evaluation_failed", "error": repr(exc), "at": utc_now()},
            )
            print(f"  evaluation failed: {exc}", flush=True)


def static_report(args: argparse.Namespace) -> None:
    from coacd_surface_metrics import ALGORITHM, measure_surface_hausdorff

    records = []
    static_paths = sorted((args.artifact_root / "static").glob("*.json"))
    if not static_paths:
        raise FileNotFoundError(f"no static artifacts under {args.artifact_root}")
    for number, path in enumerate(static_paths, start=1):
        static = json.loads(path.read_text(encoding="utf-8"))
        slug_name = static["config"]["slug"]
        cache_path = args.artifact_root / "hausdorff" / f"{slug_name}.json"
        metric = None
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("algorithm") == ALGORITHM
                and cached.get("artifact_index_sha256") == static["index_sha256"]
                and cached.get("surface_samples_per_direction")
                == args.hausdorff_samples
                and cached.get("vertex_sample_cap_per_direction")
                == args.hausdorff_vertex_samples
                and cached.get("seed") == args.hausdorff_seed
                and cached.get("scale") == list(args.scale)
            ):
                metric = cached
        if metric is None:
            print(
                f"[{number}/{len(static_paths)}] measuring Hausdorff {slug_name}",
                flush=True,
            )
            metric = measure_surface_hausdorff(
                args.input,
                Path(static["artifact"]),
                scale=tuple(args.scale),
                surface_samples=args.hausdorff_samples,
                vertex_samples=args.hausdorff_vertex_samples,
                seed=args.hausdorff_seed,
            )
            atomic_json(cache_path, metric)
        records.append(
            {
                "slug": slug_name,
                "index_sha256": static["index_sha256"],
                "parts": static["part_count"],
                "faces": static["total_faces"],
                "vertices": static["total_vertices"],
                "sampled_symmetric_hausdorff": metric[
                    "sampled_symmetric_hausdorff"
                ],
                "sampled_symmetric_hausdorff_normalized": metric[
                    "sampled_symmetric_hausdorff_normalized"
                ],
                "sampled_symmetric_hausdorff_mm": metric[
                    "sampled_symmetric_hausdorff_mm"
                ],
                "generation_seconds": static["generation_seconds"],
                "hausdorff_artifact": str(cache_path),
                "config": static["config"],
            }
        )

    def dominates(a: dict, b: dict) -> bool:
        keys = ("parts", "faces", "sampled_symmetric_hausdorff_normalized")
        return all(a[key] <= b[key] for key in keys) and any(
            a[key] < b[key] for key in keys
        )

    frontier = [
        record
        for record in records
        if not any(dominates(other, record) for other in records)
    ]
    frontier.sort(
        key=lambda item: (
            item["sampled_symmetric_hausdorff_normalized"],
            item["parts"],
            item["faces"],
        )
    )
    selection = frontier
    if len(frontier) > args.static_frontier_limit:
        indices = sorted(
            set(
                int(round(value))
                for value in np.linspace(
                    0, len(frontier) - 1, args.static_frontier_limit
                )
            )
        )
        selection = [frontier[index] for index in indices]
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "quality_metric": {
            "algorithm": ALGORITHM,
            "surface_samples_per_direction": args.hausdorff_samples,
            "vertex_sample_cap_per_direction": args.hausdorff_vertex_samples,
            "seed": args.hausdorff_seed,
        },
        "static_candidates": len(records),
        "frontier_count": len(frontier),
        "frontier": frontier,
        "dynamic_selection_limit": args.static_frontier_limit,
        "dynamic_selection_slugs": [record["slug"] for record in selection],
    }
    atomic_json(args.artifact_root / "static_pareto.json", payload)
    print(
        json.dumps(
            {
                "static_candidates": len(records),
                "frontier": len(frontier),
                "dynamic_selection": len(selection),
                "output": str(args.artifact_root / "static_pareto.json"),
            },
            indent=2,
        )
    )


def report(args: argparse.Namespace) -> None:
    from coacd_surface_metrics import ALGORITHM, measure_surface_hausdorff

    existing_pareto = args.artifact_root / "pareto.json"
    if existing_pareto.is_file():
        existing = json.loads(existing_pareto.read_text(encoding="utf-8"))
        if existing.get("quality_metric", {}).get("algorithm") != ALGORITHM:
            timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            legacy = args.artifact_root / "legacy_reports" / timestamp
            legacy.mkdir(parents=True, exist_ok=False)
            shutil.copy2(existing_pareto, legacy / "pareto.json")
            existing_csv = args.artifact_root / "pareto.csv"
            if existing_csv.is_file():
                shutil.copy2(existing_csv, legacy / "pareto.csv")
            atomic_json(
                legacy / "provenance.json",
                {
                    "archived_at_utc": utc_now(),
                    "reason": (
                        "legacy Pareto used CoACD next-merge warning as achieved "
                        "concavity; preserved before Hausdorff-based replacement"
                    ),
                    "source_pareto": str(existing_pareto),
                },
            )

    records = []
    for path in sorted((args.artifact_root / "dynamic").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        best = max(
            (
                item
                for item in result.get("translations", [])
                if item.get("bench_env_steps_per_second") is not None
            ),
            key=lambda item: item["bench_env_steps_per_second"],
            default=None,
        )
        if not result.get("eligible") or best is None:
            continue
        static = result["static"]
        cache_path = args.artifact_root / "hausdorff" / f"{result['config']['slug']}.json"
        hausdorff = None
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cache_matches = (
                cached.get("algorithm") == ALGORITHM
                and cached.get("artifact_index_sha256") == result["index_sha256"]
                and cached.get("surface_samples_per_direction")
                == args.hausdorff_samples
                and cached.get("vertex_sample_cap_per_direction")
                == args.hausdorff_vertex_samples
                and cached.get("seed") == args.hausdorff_seed
                and cached.get("scale") == list(args.scale)
            )
            if cache_matches:
                hausdorff = cached
        if hausdorff is None:
            print(
                f"measuring sampled symmetric Hausdorff: {result['config']['slug']}",
                flush=True,
            )
            hausdorff = measure_surface_hausdorff(
                args.input,
                Path(result["artifact"]),
                scale=tuple(args.scale),
                surface_samples=args.hausdorff_samples,
                vertex_samples=args.hausdorff_vertex_samples,
                seed=args.hausdorff_seed,
            )
            atomic_json(cache_path, hausdorff)
        records.append(
            {
                "slug": result["config"]["slug"],
                "index_sha256": result["index_sha256"],
                "throughput": best["bench_env_steps_per_second"],
                "translation_z": best["translation"][2],
                "parts": static["part_count"],
                "faces": static["total_faces"],
                "vertices": static["total_vertices"],
                "sampled_symmetric_hausdorff": hausdorff[
                    "sampled_symmetric_hausdorff"
                ],
                "sampled_symmetric_hausdorff_normalized": hausdorff[
                    "sampled_symmetric_hausdorff_normalized"
                ],
                "sampled_symmetric_hausdorff_mm": hausdorff[
                    "sampled_symmetric_hausdorff_mm"
                ],
                "source_to_candidate_max": hausdorff["source_to_candidate"]["max"],
                "candidate_to_source_max": hausdorff["candidate_to_source"]["max"],
                "hausdorff_artifact": str(cache_path),
                "generation_seconds": static["generation_seconds"],
                "config": result["config"],
            }
        )

    def dominates(a: dict, b: dict) -> bool:
        no_worse = (
            a["throughput"] >= b["throughput"]
            and a["faces"] <= b["faces"]
            and a["sampled_symmetric_hausdorff_normalized"]
            <= b["sampled_symmetric_hausdorff_normalized"]
            and a["parts"] <= b["parts"]
        )
        strict = (
            a["throughput"] > b["throughput"]
            or a["faces"] < b["faces"]
            or a["sampled_symmetric_hausdorff_normalized"]
            < b["sampled_symmetric_hausdorff_normalized"]
            or a["parts"] < b["parts"]
        )
        return no_worse and strict

    frontier = [record for record in records if not any(dominates(other, record) for other in records)]
    frontier.sort(
        key=lambda item: (
            -item["throughput"],
            item["sampled_symmetric_hausdorff_normalized"],
            item["faces"],
        )
    )
    atomic_json(
        args.artifact_root / "pareto.json",
        {
            "format_version": 2,
            "created_at_utc": utc_now(),
            "quality_metric": {
                "algorithm": ALGORITHM,
                "surface_samples_per_direction": args.hausdorff_samples,
                "vertex_sample_cap_per_direction": args.hausdorff_vertex_samples,
                "seed": args.hausdorff_seed,
                "units": "model coordinates, millimetres, and bbox-normalized",
            },
            "eligible": len(records),
            "frontier": frontier,
        },
    )
    output_csv = args.artifact_root / "pareto.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "slug",
            "throughput",
            "translation_z",
            "parts",
            "faces",
            "vertices",
            "sampled_symmetric_hausdorff",
            "sampled_symmetric_hausdorff_normalized",
            "sampled_symmetric_hausdorff_mm",
            "source_to_candidate_max",
            "candidate_to_source_max",
            "generation_seconds",
            "index_sha256",
            "hausdorff_artifact",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: record[field] for field in fields} for record in frontier)
    print(json.dumps({"eligible": len(records), "frontier": len(frontier), "pareto": str(args.artifact_root / 'pareto.json')}, indent=2))
    for record in frontier:
        print(
            f"{record['slug']} rate={record['throughput']:,.0f} "
            f"parts={record['parts']} faces={record['faces']} "
            f"hausdorff={record['sampled_symmetric_hausdorff_mm']:.4g}mm "
            f"normalized={record['sampled_symmetric_hausdorff_normalized']:.4g} "
            f"z={record['translation_z']:.9f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("generate", "static-report", "evaluate", "report", "all"),
        default="all",
    )
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scale", nargs=3, type=float, default=(0.7, 0.7, 0.7))
    parser.add_argument("--asset-python", required=True)
    parser.add_argument("--runtime-python", required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--bodies", nargs="+", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--mjwarp-compatibility",
        dest="mjwarp_compatibility",
        choices=(
            "strict",
            "zero_box_mesh_margins",
            "disable_multiccd_nativeccd",
        ),
        default="strict",
    )
    parser.add_argument("--checkpoint-guard", type=Path)
    parser.add_argument("--demo-ids", default="0,1,2,3,4")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--bench-worlds", type=int, default=1024)
    parser.add_argument("--bench-steps", type=int, default=100)
    parser.add_argument("--bench-repeats", type=int, default=5)
    parser.add_argument("--hausdorff-samples", type=int, default=20_000)
    parser.add_argument("--hausdorff-vertex-samples", type=int, default=10_000)
    parser.add_argument("--hausdorff-seed", type=int, default=0)
    parser.add_argument("--max-bench-translations", type=int, default=5)
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--anchor-translation-z", type=float, default=0.0015942)
    parser.add_argument("--target-support-z", type=float, default=0.0015942)
    parser.add_argument("--translation-radius", type=float, default=0.00035)
    parser.add_argument("--min-world-success-rate", type=float, default=1.0)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--target-support-from-mjcf", type=Path)
    parser.add_argument("--target-support-body", default="object")
    parser.add_argument("--target-support-collision-group", type=int, default=0)
    parser.add_argument("--gpu-poll-seconds", type=float, default=30.0)
    parser.add_argument("--cpu-affinity", default="0-3")
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--nice", type=int, default=15)
    parser.add_argument("--include-experimental-n50", action="store_true")
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--plan-json", type=Path)
    parser.add_argument(
        "--search-profile", choices=("default", "expanded"), default="default"
    )
    parser.add_argument("--evaluate-slugs", nargs="+")
    parser.add_argument("--evaluate-selection", type=Path)
    parser.add_argument("--static-frontier-limit", type=int, default=24)
    parser.add_argument(
        "--repair-graph-gates",
        action="store_true",
        help="rerun only failed graph gates in cached dynamic results",
    )
    parser.add_argument(
        "--requalify-cached",
        action="store_true",
        help=(
            "preserve and rerun a cached candidate when its expert result meets "
            "the current gate but benchmark/Graph evidence is missing"
        ),
    )
    parser.add_argument(
        "--repair-best-translations",
        action="store_true",
        help=(
            "benchmark and Graph-check the cached translation with maximum "
            "expert success while preserving earlier measurements"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.expanduser().resolve()
    args.artifact_root = args.artifact_root.expanduser().resolve()
    args.input = args.input.expanduser().resolve()
    if args.plan_json is not None:
        args.plan_json = args.plan_json.expanduser().resolve()
        if not args.plan_json.is_file():
            raise FileNotFoundError(args.plan_json)
    if args.evaluate_selection is not None:
        args.evaluate_selection = args.evaluate_selection.expanduser().resolve()
        if not args.evaluate_selection.is_file():
            raise FileNotFoundError(args.evaluate_selection)
    if not 0.0 <= args.min_world_success_rate <= 1.0:
        raise ValueError("--min-world-success-rate must be in [0, 1]")
    if args.max_bench_translations < 1:
        raise ValueError("--max-bench-translations must be positive")
    if args.hausdorff_samples < 100 or args.hausdorff_vertex_samples < 1:
        raise ValueError("Hausdorff sample counts are invalid")
    if args.hausdorff_seed < 0:
        raise ValueError("--hausdorff-seed must be nonnegative")
    if args.static_frontier_limit < 1:
        raise ValueError("--static-frontier-limit must be positive")
    if not 0 <= args.target_support_collision_group <= 5:
        raise ValueError("--target-support-collision-group must be in [0, 5]")
    if args.target_support_from_mjcf is not None:
        args.target_support_from_mjcf = args.target_support_from_mjcf.expanduser().resolve()
        if not args.target_support_from_mjcf.is_file():
            raise FileNotFoundError(args.target_support_from_mjcf)
        args.target_support_z = collision_support_z(
            args.target_support_from_mjcf,
            args.target_support_body,
            args.target_support_collision_group,
        )
        print(
            f"automatic target support z={args.target_support_z:.9f} from "
            f"{args.target_support_from_mjcf}:{args.target_support_body}",
            flush=True,
        )
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.artifact_root / ".sweep.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another sweep owns {lock_path}")
        if args.plan_json is not None:
            plan = load_plan(args.plan_json)
        elif args.search_profile == "expanded":
            plan = expanded_plan()
        else:
            plan = default_plan(args.include_experimental_n50)
        if args.max_candidates:
            plan = plan[: args.max_candidates]
        if args.mode in ("generate", "all"):
            atomic_json(
                args.artifact_root / "plan.json",
                {"created_at_utc": utc_now(), "plan": plan},
            )
            generate(args, plan)
        if args.mode == "static-report":
            static_report(args)
        if args.mode in ("evaluate", "all"):
            evaluate(args)
        if args.mode in ("report", "all"):
            report(args)


if __name__ == "__main__":
    main()
