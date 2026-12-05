#!/usr/bin/env python3
"""Resumable visual, semantic and MJWarp throughput qualification for CoACD Pareto points."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from coacd_pareto_sweep import collision_support_z, parse_bench, parse_expert


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bddl_instances(text: str, asset: str) -> list[str]:
    pattern = re.compile(
        rf"(?m)^\s*([A-Za-z0-9_ ]+?)\s+-\s+{re.escape(asset)}\s*$"
    )
    result: list[str] = []
    for match in pattern.finditer(text):
        for value in match.group(1).split():
            if value.startswith(asset + "_") and value not in result:
                result.append(value)
    for value in re.findall(rf"\b{re.escape(asset)}_[0-9]+\b", text):
        if value not in result:
            result.append(value)
    return result


def collision_body_names(
    body_names: dict[int, str], collision_body_ids: set[int], instances: list[str]
) -> list[str]:
    result = []
    for body_id in sorted(collision_body_ids):
        name = body_names.get(body_id, "")
        if any(name == instance or name.startswith(instance + "_") for instance in instances):
            result.append(name)
    return result


def standalone_collision_body(xml_path: Path) -> str:
    root = ET.parse(xml_path).getroot()
    selected = []
    for body in root.iter("body"):
        enabled = [
            geom
            for geom in body.findall("geom")
            if int(geom.get("group", "0")) == 0
            and (int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1")))
        ]
        if enabled and body.get("name"):
            selected.append(body.get("name"))
    if len(selected) != 1:
        raise ValueError(
            f"expected one collision-bearing standalone body in {xml_path}, got {selected}"
        )
    return selected[0]


def asset_xml(repo_root: Path, asset: str, source: dict) -> Path:
    root = repo_root / "LIBERO/libero/libero/assets"
    category = source.get("category")
    if not category or Path(category).name != category:
        raise ValueError(f"invalid inventory category for {asset}: {category!r}")
    path = root / category / asset / f"{asset}.xml"
    if not path.is_file():
        raise FileNotFoundError(f"inventory-selected standalone MJCF is missing: {path}")
    expected = source.get("xml_sha256")
    if expected and sha256_file(path) != expected:
        raise RuntimeError(f"inventory-selected standalone MJCF changed: {path}")
    return path


def candidate_asset_sources(candidates: list[dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    inventories: dict[Path, dict] = {}
    for record in candidates:
        artifact = Path(record["artifact"]).expanduser().resolve()
        inventory_path = artifact.parents[2] / "inventory.json"
        if inventory_path not in inventories:
            inventories[inventory_path] = json.loads(
                inventory_path.read_text(encoding="utf-8")
            )
        matches = [
            item
            for item in inventories[inventory_path].get("assets", [])
            if item.get("asset") == record["asset"]
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one inventory source for {record['asset']} in {inventory_path}"
            )
        source = {
            key: matches[0].get(key)
            for key in ("asset", "category", "canonical_sha256", "xml_sha256")
        }
        previous = result.get(record["asset"])
        if previous is not None and source != previous:
            raise RuntimeError(f"inventory source changed for {record['asset']}")
        result[record["asset"]] = source
    return result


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


def guard_gpu(gpu: int, poll_seconds: int) -> None:
    while True:
        pids = compute_pids(gpu)
        if not pids:
            return
        print(f"GPU {gpu} busy with {pids}; waiting", flush=True)
        time.sleep(poll_seconds)


def command_environment(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_GL": "egl",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": (
                f"{args.repo_root / 'scripts'}:{args.repo_root / 'LIBERO'}:"
                f"{env.get('PYTHONPATH', '')}"
            ),
        }
    )
    return env


def run_cached(
    status_path: Path,
    log_path: Path,
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
) -> dict:
    if status_path.is_file():
        cached = json.loads(status_path.read_text(encoding="utf-8"))
        if cached.get("command") != command:
            raise RuntimeError(f"cached command differs for {status_path}")
        if not log_path.is_file() or cached.get("log_sha256") != sha256_file(log_path):
            raise RuntimeError(f"cached log is missing or changed for {status_path}")
        return cached
    if log_path.exists():
        timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        interrupted = log_path.with_name(f"{log_path.name}.interrupted.{timestamp}")
        os.replace(log_path, interrupted)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    begin = time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(f"# started_at_utc={started}\n# command={command!r}\n")
        stream.flush()
        result = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        stream.write(f"# returncode={result.returncode} finished_at_utc={utc_now()}\n")
    payload = {
        "format_version": 1,
        "command": command,
        "returncode": result.returncode,
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "elapsed_seconds": time.monotonic() - begin,
        "log": str(log_path),
        "log_sha256": sha256_file(log_path),
    }
    atomic_json(status_path, payload)
    return payload


def task_candidates(args: argparse.Namespace, assets: list[str]) -> dict[str, list[dict]]:
    from libero.libero import benchmark, get_libero_path

    result = {asset: [] for asset in assets}
    benchmark_dict = benchmark.get_benchmark_dict()
    for suite_index, suite in enumerate(args.suites):
        bench = benchmark_dict[suite]()
        for task_id in range(bench.n_tasks):
            task = bench.get_task(task_id)
            bddl_path = (
                Path(get_libero_path("bddl_files"))
                / task.problem_folder
                / task.bddl_file
            )
            text = bddl_path.read_text(encoding="utf-8")
            goal = text.split("(:goal", 1)[1] if "(:goal" in text else ""
            dataset = (
                Path(get_libero_path("datasets"))
                / suite
                / f"{task.name}_demo.hdf5"
            )
            for asset in assets:
                instances = bddl_instances(text, asset)
                if not instances:
                    continue
                result[asset].append(
                    {
                        "suite": suite,
                        "suite_priority": suite_index,
                        "task_id": task_id,
                        "task_name": task.name,
                        "task_language": task.language,
                        "bddl": str(bddl_path),
                        "dataset": str(dataset),
                        "dataset_exists": dataset.is_file(),
                        "instances": instances,
                        "goal_mentions_asset": any(
                            re.search(rf"\b{re.escape(instance)}\b", goal)
                            for instance in instances
                        ),
                    }
                )
    for values in result.values():
        values.sort(
            key=lambda item: (
                not item["dataset_exists"],
                not item["goal_mentions_asset"],
                item["suite_priority"],
                item["task_id"],
            )
        )
    return result


def compile_task_metadata(candidate: dict) -> dict:
    import mujoco
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(
        bddl_file_name=candidate["bddl"],
        use_camera_obs=False,
        has_offscreen_renderer=False,
        camera_heights=64,
        camera_widths=64,
    )
    try:
        env.seed(0)
        env.reset()
        xml = env.sim.model.get_xml()
    finally:
        env.close()
    model = mujoco.MjModel.from_xml_string(xml)
    names = {
        body_id: (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        )
        for body_id in range(model.nbody)
    }
    collision_ids = {
        int(model.geom_bodyid[geom_id])
        for geom_id in range(model.ngeom)
        if int(model.geom_group[geom_id]) == 0
        and (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]))
    }
    return {
        "body_names": names,
        "collision_body_ids": collision_ids,
        "source_model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
    }


def discover_task_plan(
    args: argparse.Namespace,
    assets: list[str],
    report_sha256: str,
    asset_sources: dict[str, dict],
) -> dict:
    plan_path = args.output_root / "task_plan.json"
    if plan_path.is_file():
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
        if (
            cached.get("static_report_sha256") == report_sha256
            and cached.get("assets") == assets
            and cached.get("suites") == args.suites
            and cached.get("asset_sources") == asset_sources
        ):
            return cached
        raise RuntimeError(f"task plan inputs changed: {plan_path}")

    candidates = task_candidates(args, assets)
    compiled: dict[tuple[str, int], dict] = {}
    assignments = []
    for asset in assets:
        source_xml = asset_xml(args.repo_root, asset, asset_sources[asset])
        standalone_body = standalone_collision_body(source_xml)
        assignment = {
            "asset": asset,
            "source_mjcf": str(source_xml),
            "source_mjcf_sha256": sha256_file(source_xml),
            "standalone_collision_body": standalone_body,
            "status": "not_applicable",
            "reason": "no official task with an available demonstration",
            "candidate_task_count": len(candidates[asset]),
            "available_demo_candidate_count": sum(
                bool(item["dataset_exists"]) for item in candidates[asset]
            ),
        }
        for candidate in candidates[asset]:
            if not candidate["dataset_exists"]:
                continue
            key = (candidate["suite"], candidate["task_id"])
            if key not in compiled:
                try:
                    compiled[key] = compile_task_metadata(candidate)
                except Exception as exc:
                    compiled[key] = {"error": f"{type(exc).__name__}: {exc}"}
            metadata = compiled[key]
            if "error" in metadata:
                continue
            bodies = collision_body_names(
                metadata["body_names"],
                metadata["collision_body_ids"],
                candidate["instances"],
            )
            if not bodies:
                continue
            assignment.update(
                {
                    **{
                        name: value
                        for name, value in candidate.items()
                        if name != "suite_priority"
                    },
                    "runtime_collision_bodies": bodies,
                    "source_model_xml_sha256": metadata["source_model_xml_sha256"],
                    "status": "ready",
                    "reason": None,
                }
            )
            break
        if assignment["status"] != "ready":
            if assignment["candidate_task_count"] == 0:
                assignment["reason"] = "no official BDDL task references this asset"
            elif assignment["available_demo_candidate_count"] == 0:
                assignment["reason"] = "official task exists but no demonstration is available"
            else:
                assignment["reason"] = (
                    "official demonstration exists but no matching collision body "
                    "is present in the compiled MuJoCo task"
                )
        assignments.append(assignment)
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "static_report_sha256": report_sha256,
        "assets": assets,
        "asset_sources": asset_sources,
        "suites": args.suites,
        "assignments": assignments,
    }
    atomic_json(plan_path, payload)
    return payload


def candidate_slug(record: dict) -> str:
    cap = int(record["configured_max_convex_hull"])
    return f"{record['mcts_config']}_cap{cap:03d}_{record['index_sha256'][:10]}"


def translation_slug(translation: tuple[float, float, float]) -> str:
    value = int(round(translation[2] * 1_000_000_000))
    return f"z{value:+010d}".replace("+", "p").replace("-", "m")


def artifact_bounds_min(record: dict) -> list[float]:
    index = json.loads((Path(record["artifact"]) / "index.json").read_text(encoding="utf-8"))
    assets = index.get("assets", [])
    if len(assets) != 1:
        raise ValueError(f"expected one asset in {record['artifact']}")
    return list(assets[0]["source_mesh"]["bounds"][0])


def translations_for_asset(
    assignment: dict, record: dict, radius: float
) -> tuple[list[tuple[float, float, float]], dict]:
    minimum_z = float(artifact_bounds_min(record)[2])
    support = {"method": "standalone_collision_support", "minimum_source_z": minimum_z}
    try:
        target = collision_support_z(
            Path(assignment["source_mjcf"]),
            assignment["standalone_collision_body"],
            0,
        )
        exact = target - minimum_z
        if abs(exact) > 0.05:
            raise ValueError(f"support-derived translation is implausible: {exact}")
        support["target_support_z"] = target
        support["exact_translation_z"] = exact
    except Exception as exc:
        exact = 0.0
        support.update(
            {
                "method": "zero_anchor_fallback",
                "error": f"{type(exc).__name__}: {exc}",
                "exact_translation_z": exact,
            }
        )
    values = [0.0, exact, 0.5 * exact, exact - radius, exact + radius]
    translations = []
    for value in values:
        candidate = (0.0, 0.0, round(float(value), 9))
        if candidate not in translations:
            translations.append(candidate)
    return translations, support


def render_variant(
    args: argparse.Namespace,
    record: dict,
    assignment: dict,
    translation: tuple[float, float, float],
    output_root: Path,
) -> dict:
    variant = output_root / translation_slug(translation)
    candidate_root = variant / "candidate"
    render_root = variant / "render"
    source_mjcf = Path(assignment["source_mjcf"])
    candidate_mjcf = candidate_root / source_mjcf.name
    manifest = candidate_root / "candidate_manifest.json"
    candidate_status = variant / "candidate.status.json"
    render_status = variant / "render.status.json"
    env = command_environment(args)

    candidate_command = [
        str(args.asset_python),
        str(args.repo_root / "scripts/mjcf_coacd_candidate.py"),
        "--mjcf",
        str(source_mjcf),
        "--coacd-output",
        record["artifact"],
        "--output-root",
        str(candidate_root),
        "--body",
        assignment["standalone_collision_body"],
        "--translation",
        *(str(value) for value in translation),
    ]
    if not manifest.is_file():
        run_cached(
            candidate_status,
            variant / "candidate.log",
            candidate_command,
            cwd=args.repo_root,
            env=env,
        )
    elif not candidate_status.is_file():
        atomic_json(
            candidate_status,
            {
                "format_version": 1,
                "command": candidate_command,
                "returncode": 0,
                "recovered_existing_candidate": True,
                "log": None,
                "log_sha256": None,
            },
        )
    if not candidate_mjcf.is_file():
        return {"status": "candidate_failed", "root": str(variant)}

    render_command = [
        str(args.asset_python),
        str(args.repo_root / "scripts/render_coacd_asset_compare.py"),
        "--original-mjcf",
        str(source_mjcf),
        "--candidate-mjcf",
        str(candidate_mjcf),
        "--output-dir",
        str(render_root),
    ]
    summary_path = render_root / "render_summary.json"
    if not summary_path.is_file():
        guard_gpu(args.gpu, args.gpu_poll_seconds)
        run_cached(
            render_status,
            variant / "render.log",
            render_command,
            cwd=args.repo_root,
            env=env,
        )
    if not summary_path.is_file():
        return {"status": "render_failed", "root": str(variant)}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "status": "complete",
        "root": str(variant),
        "translation": list(translation),
        "visual_identity_pass": bool(summary.get("visual_identity_pass")),
        "comparison_grid": summary.get("comparison_grid"),
        "candidate_grid": summary.get("candidate_grid"),
        "render_summary": str(summary_path),
    }


def expert_command(
    args: argparse.Namespace,
    assignment: dict,
    record: dict | None,
    translation: tuple[float, float, float] | None,
) -> list[str]:
    command = [
        str(args.runtime_python),
        str(args.repo_root / "scripts/test_warp_torque_osc_libero.py"),
        "--suite",
        assignment["suite"],
        "--task_id",
        str(assignment["task_id"]),
        "--demo_ids",
        args.demo_ids,
        "--dataset",
        assignment["dataset"],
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
        "0",
        "--skip_reward",
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]
    if record is not None and translation is not None:
        command += [
            "--coacd_output",
            record["artifact"],
            "--coacd_bodies",
            *assignment["runtime_collision_bodies"],
            "--coacd_translation",
            *(str(value) for value in translation),
        ]
    return command


def bench_command(
    args: argparse.Namespace,
    assignment: dict,
    record: dict | None,
    translation: tuple[float, float, float] | None,
) -> list[str]:
    command = [
        str(args.runtime_python),
        str(args.repo_root / "scripts/warp_vec_bench.py"),
        "--suite",
        assignment["suite"],
        "--task_id",
        str(assignment["task_id"]),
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
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]
    if record is not None and translation is not None:
        command += [
            "--coacd_output",
            record["artifact"],
            "--coacd_bodies",
            *assignment["runtime_collision_bodies"],
            "--coacd_translation",
            *(str(value) for value in translation),
        ]
    return command


def graph_command(
    args: argparse.Namespace,
    assignment: dict,
    record: dict,
    translation: tuple[float, float, float],
) -> list[str]:
    return [
        str(args.runtime_python),
        str(args.repo_root / "scripts/test_warp_torque_osc_graph.py"),
        "--suite",
        assignment["suite"],
        "--task_id",
        str(assignment["task_id"]),
        "--device",
        "cuda",
        "--coacd_output",
        record["artifact"],
        "--coacd_bodies",
        *assignment["runtime_collision_bodies"],
        "--coacd_translation",
        *(str(value) for value in translation),
        "--mjwarp_compatibility",
        args.mjwarp_compatibility,
    ]


def parsed_expert(status: dict) -> dict:
    if not status.get("log"):
        return {"success_worlds": None, "world_trials": None, "graph_captured": False}
    text = Path(status["log"]).read_text(encoding="utf-8", errors="replace")
    return parse_expert(text)


def parsed_bench(status: dict) -> float | None:
    if not status.get("log"):
        return None
    text = Path(status["log"]).read_text(encoding="utf-8", errors="replace")
    if "FAILED:" in text:
        return None
    return parse_bench(text)


def baseline_for_task(args: argparse.Namespace, assignment: dict) -> dict:
    task_key = f"{assignment['suite']}_task{int(assignment['task_id']):03d}"
    root = args.output_root / "baselines" / task_key
    aggregate = root / "baseline.json"
    if aggregate.is_file():
        return json.loads(aggregate.read_text(encoding="utf-8"))
    env = command_environment(args)
    guard_gpu(args.gpu, args.gpu_poll_seconds)
    expert_status = run_cached(
        root / "expert.status.json",
        root / "expert.log",
        expert_command(args, assignment, None, None),
        cwd=args.repo_root,
        env=env,
    )
    expert = parsed_expert(expert_status)
    guard_gpu(args.gpu, args.gpu_poll_seconds)
    bench_status = run_cached(
        root / "bench.status.json",
        root / "bench.log",
        bench_command(args, assignment, None, None),
        cwd=args.repo_root,
        env=env,
    )
    throughput = parsed_bench(bench_status)
    trials = expert.get("world_trials")
    successes = expert.get("success_worlds")
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "task_key": task_key,
        "suite": assignment["suite"],
        "task_id": assignment["task_id"],
        "task_language": assignment["task_language"],
        "success_worlds": successes,
        "world_trials": trials,
        "graph_captured": expert.get("graph_captured", False),
        "semantic_gate_pass": bool(
            trials
            and successes is not None
            and successes / trials >= args.min_world_success_rate
        ),
        "throughput_env_steps_per_second": throughput,
        "expert_status": expert_status,
        "bench_status": bench_status,
    }
    atomic_json(aggregate, payload)
    return payload


def evaluate_candidate(
    args: argparse.Namespace,
    record: dict,
    assignment: dict,
    baseline: dict,
    static_render: dict,
) -> dict:
    slug = candidate_slug(record)
    root = args.output_root / "assets" / record["asset"] / "candidates" / slug
    dynamic_path = root / "dynamic.json"
    if dynamic_path.is_file():
        return json.loads(dynamic_path.read_text(encoding="utf-8"))
    translations, support = translations_for_asset(
        assignment, record, args.translation_radius
    )
    env = command_environment(args)
    attempts = []
    for index, translation in enumerate(translations):
        guard_gpu(args.gpu, args.gpu_poll_seconds)
        status = run_cached(
            root / f"expert_t{index}.status.json",
            root / f"expert_t{index}.log",
            expert_command(args, assignment, record, translation),
            cwd=args.repo_root,
            env=env,
        )
        attempts.append(
            {
                "translation": list(translation),
                **parsed_expert(status),
                "returncode": status["returncode"],
                "status": status,
            }
        )
    valid = [item for item in attempts if item.get("success_worlds") is not None]
    valid.sort(
        key=lambda item: (
            -int(item["success_worlds"]),
            translations.index(tuple(item["translation"])),
        )
    )
    selected = valid[0] if valid else None
    graph = None
    throughput = None
    selected_render = static_render
    if selected is not None:
        translation = tuple(float(value) for value in selected["translation"])
        guard_gpu(args.gpu, args.gpu_poll_seconds)
        graph_status = run_cached(
            root / "graph.status.json",
            root / "graph.log",
            graph_command(args, assignment, record, translation),
            cwd=args.repo_root,
            env=env,
        )
        graph_text = Path(graph_status["log"]).read_text(
            encoding="utf-8", errors="replace"
        )
        graph = {
            "returncode": graph_status["returncode"],
            "pass": graph_status["returncode"] == 0
            and "equivalence PASS" in graph_text,
            "status": graph_status,
        }
        guard_gpu(args.gpu, args.gpu_poll_seconds)
        bench_status = run_cached(
            root / "bench.status.json",
            root / "bench.log",
            bench_command(args, assignment, record, translation),
            cwd=args.repo_root,
            env=env,
        )
        throughput = parsed_bench(bench_status)
        if any(abs(value) > 0 for value in translation):
            selected_render = render_variant(
                args, record, assignment, translation, root / "selected_render"
            )
    trials = selected.get("world_trials") if selected else None
    successes = selected.get("success_worlds") if selected else None
    semantic_pass = bool(
        trials
        and successes is not None
        and successes / trials >= args.min_world_success_rate
    )
    baseline_rate = baseline.get("throughput_env_steps_per_second")
    throughput_ratio = (
        throughput / baseline_rate
        if throughput is not None and baseline_rate not in (None, 0)
        else None
    )
    visual_pass = bool(selected_render.get("visual_identity_pass"))
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "asset": record["asset"],
        "candidate_slug": slug,
        "mcts_config": record["mcts_config"],
        "configured_max_convex_hull": record["configured_max_convex_hull"],
        "part_count": record["part_count"],
        "output_faces": record["output_faces"],
        "sampled_symmetric_hausdorff_mm": record[
            "sampled_symmetric_hausdorff_mm"
        ],
        "sampled_symmetric_hausdorff_normalized": record[
            "sampled_symmetric_hausdorff_normalized"
        ],
        "index_sha256": record["index_sha256"],
        "artifact": record["artifact"],
        "task_assignment": assignment,
        "baseline": baseline,
        "support_alignment": support,
        "translations": attempts,
        "selected_translation": selected["translation"] if selected else None,
        "selected_success_worlds": successes,
        "world_trials": trials,
        "semantic_gate_pass": semantic_pass,
        "graph": graph,
        "throughput_env_steps_per_second": throughput,
        "baseline_throughput_env_steps_per_second": baseline_rate,
        "throughput_ratio": throughput_ratio,
        "static_render": static_render,
        "selected_render": selected_render,
        "visual_identity_pass": visual_pass,
        "eligible": bool(
            baseline.get("semantic_gate_pass")
            and semantic_pass
            and graph
            and graph.get("pass")
            and throughput_ratio is not None
            and visual_pass
        ),
        "manual_collision_review_required": True,
    }
    atomic_json(dynamic_path, payload)
    return payload


def dynamic_dominates(first: dict, second: dict) -> bool:
    minimize = (
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff_normalized",
    )
    no_worse = all(first[field] <= second[field] for field in minimize) and (
        first["throughput_ratio"] >= second["throughput_ratio"]
    )
    strict = any(first[field] < second[field] for field in minimize) or (
        first["throughput_ratio"] > second["throughput_ratio"]
    )
    return no_worse and strict


def dynamic_frontier(records: list[dict]) -> list[dict]:
    eligible = [item for item in records if item.get("eligible")]
    return [
        item
        for item in eligible
        if not any(
            other is not item and dynamic_dominates(other, item)
            for other in eligible
            if other["asset"] == item["asset"]
        )
    ]


def write_candidate_csv(path: Path, records: list[dict]) -> None:
    fields = [
        "asset",
        "candidate_slug",
        "mcts_config",
        "configured_max_convex_hull",
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff_mm",
        "sampled_symmetric_hausdorff_normalized",
        "selected_success_worlds",
        "world_trials",
        "semantic_gate_pass",
        "throughput_env_steps_per_second",
        "baseline_throughput_env_steps_per_second",
        "throughput_ratio",
        "visual_identity_pass",
        "eligible",
        "index_sha256",
        "artifact",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def plot_dynamic_grid(
    output_dir: Path,
    assets: list[str],
    records: list[dict],
    frontier: list[dict],
    *,
    x_field: str,
    xlabel: str,
    filename: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    columns = 6
    rows = math.ceil(len(assets) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(24, 3.6 * rows))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.92, bottom=0.09, hspace=0.42, wspace=0.28)
    for axis, asset in zip(np.asarray(axes).flat, assets):
        points = [
            item
            for item in records
            if item["asset"] == asset and item.get("throughput_ratio") is not None
        ]
        selected = [item for item in frontier if item["asset"] == asset]
        if points:
            axis.scatter(
                [item[x_field] for item in points],
                [item["throughput_ratio"] for item in points],
                c=["#167d8d" if item.get("semantic_gate_pass") else "#aeb4b8" for item in points],
                s=24,
                linewidths=0,
            )
        if selected:
            ordered = sorted(selected, key=lambda item: item[x_field])
            axis.plot(
                [item[x_field] for item in ordered],
                [item["throughput_ratio"] for item in ordered],
                color="#c23b22",
                marker="o",
                linewidth=1.8,
                markersize=3.2,
            )
        axis.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
        axis.set_title(asset, fontsize=8.5)
        axis.grid(True, alpha=0.2)
        axis.tick_params(labelsize=7)
    for axis in np.asarray(axes).flat[len(assets) :]:
        axis.set_visible(False)
    fig.supxlabel(xlabel)
    fig.supylabel("Candidate / original MJWarp throughput")
    fig.suptitle(
        "LIBERO CoACD dynamic qualification\nraw measured throughput ratios; no fitting or interpolation",
        fontsize=14,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color="#167d8d", label="semantic gate pass"),
            Line2D([], [], marker="o", linestyle="", color="#aeb4b8", label="semantic gate fail"),
            Line2D([], [], color="#c23b22", marker="o", label="dynamic Pareto"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def contact_sheets(args: argparse.Namespace, records: list[dict]) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    output = []
    root = args.output_root / "reports/contact_sheets"
    root.mkdir(parents=True, exist_ok=True)
    for asset in sorted({item["asset"] for item in records}):
        points = [item for item in records if item["asset"] == asset]
        grids = [
            (
                item,
                item.get("selected_render", {}).get("comparison_grid")
                or item.get("static_render", {}).get("comparison_grid"),
            )
            for item in points
        ]
        grids = [(item, path) for item, path in grids if path and Path(path).is_file()]
        if not grids:
            continue
        columns = 2
        rows = math.ceil(len(grids) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(16, 6 * rows), squeeze=False)
        for axis, (item, path) in zip(axes.flat, grids):
            axis.imshow(mpimg.imread(path))
            axis.set_title(
                f"{item['candidate_slug']} | {item.get('selected_success_worlds')}/{item.get('world_trials')} | "
                f"throughput={item.get('throughput_ratio')}",
                fontsize=8,
            )
            axis.axis("off")
        for axis in axes.flat[len(grids) :]:
            axis.axis("off")
        fig.suptitle(f"{asset}: original vs CoACD collision overlays", fontsize=13)
        fig.tight_layout()
        path = root / f"{asset}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        output.append({"asset": asset, "contact_sheet": str(path), "candidates": len(grids)})
    return output


def write_reports(args: argparse.Namespace, records: list[dict], plan: dict) -> dict:
    report_root = args.output_root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    frontier = dynamic_frontier(records)
    write_candidate_csv(report_root / "candidate_results.csv", records)
    write_candidate_csv(report_root / "dynamic_pareto.csv", frontier)
    assets = sorted({item["asset"] for item in records})
    plot_dynamic_grid(
        report_root,
        assets,
        records,
        frontier,
        x_field="part_count",
        xlabel="Actual output convex hull count",
        filename="all_assets_hulls_vs_throughput_ratio.png",
    )
    plot_dynamic_grid(
        report_root,
        assets,
        records,
        frontier,
        x_field="sampled_symmetric_hausdorff_normalized",
        xlabel="Sampled symmetric Hausdorff / source bbox diagonal",
        filename="all_assets_hausdorff_vs_throughput_ratio.png",
    )
    sheets = contact_sheets(args, records)
    assignments = {item["asset"]: item for item in plan["assignments"]}
    summary = []
    for asset in sorted(assignments):
        points = [item for item in records if item["asset"] == asset]
        summary.append(
            {
                "asset": asset,
                "task_status": assignments[asset]["status"],
                "candidates": len(points),
                "semantic_pass": sum(bool(item.get("semantic_gate_pass")) for item in points),
                "eligible": sum(bool(item.get("eligible")) for item in points),
                "dynamic_pareto": sum(item["asset"] == asset for item in frontier),
            }
        )
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "minimum_world_success_rate": args.min_world_success_rate,
        "minimum_success_worlds_for_default_5x8": math.ceil(
            args.min_world_success_rate * args.worlds * len(args.demo_ids.split(","))
        ),
        "mjwarp_compatibility": args.mjwarp_compatibility,
        "candidate_count": len(records),
        "eligible_count": sum(bool(item.get("eligible")) for item in records),
        "dynamic_pareto_count": len(frontier),
        "asset_summary": summary,
        "contact_sheets": sheets,
        "records": records,
        "dynamic_pareto": frontier,
    }
    atomic_json(report_root / "autopilot_report.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--static-report", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--asset-python", type=Path, required=True)
    parser.add_argument("--runtime-python", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--suites",
        nargs="+",
        default=("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"),
    )
    parser.add_argument("--demo-ids", default="0,1,2,3,4")
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--min-world-success-rate", type=float, default=0.875)
    parser.add_argument("--bench-worlds", type=int, default=1024)
    parser.add_argument("--bench-steps", type=int, default=100)
    parser.add_argument("--bench-repeats", type=int, default=5)
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--translation-radius", type=float, default=0.00075)
    parser.add_argument("--gpu-poll-seconds", type=int, default=60)
    parser.add_argument("--mjwarp-compatibility", default="strict", choices=("strict",))
    args = parser.parse_args()
    for name in ("repo_root", "static_report", "output_root", "asset_python", "runtime_python"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not args.static_report.is_file():
        parser.error(f"missing static report: {args.static_report}")
    if not args.asset_python.is_file() or not args.runtime_python.is_file():
        parser.error("asset and runtime Python paths must exist")
    if args.gpu < 0 or args.worlds < 1 or args.bench_worlds < 1:
        parser.error("GPU and world values are invalid")
    if not 0.0 <= args.min_world_success_rate <= 1.0:
        parser.error("minimum success rate must be in [0, 1]")
    if args.translation_radius < 0 or args.gpu_poll_seconds < 1:
        parser.error("translation radius or GPU poll interval is invalid")
    if not [value for value in args.demo_ids.split(",") if value.strip()]:
        parser.error("demo IDs must be non-empty")
    return args


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    static = json.loads(args.static_report.read_text(encoding="utf-8"))
    candidates = list(static.get("static_pareto", []))
    if not candidates:
        raise RuntimeError("static report has no Pareto candidates")
    assets = sorted({item["asset"] for item in candidates})
    asset_sources = candidate_asset_sources(candidates)
    report_hash = sha256_file(args.static_report)
    plan = discover_task_plan(args, assets, report_hash, asset_sources)
    assignments = {item["asset"]: item for item in plan["assignments"]}
    records = []
    for index, record in enumerate(candidates, start=1):
        asset = record["asset"]
        slug = candidate_slug(record)
        assignment = assignments[asset]
        print(f"[{index}/{len(candidates)}] {asset} {slug}", flush=True)
        candidate_root = args.output_root / "assets" / asset / "candidates" / slug
        static_render = render_variant(
            args,
            record,
            assignment,
            (0.0, 0.0, 0.0),
            candidate_root / "static_render",
        )
        if assignment["status"] != "ready":
            payload = {
                "format_version": 1,
                "asset": asset,
                "candidate_slug": slug,
                "mcts_config": record["mcts_config"],
                "configured_max_convex_hull": record["configured_max_convex_hull"],
                "part_count": record["part_count"],
                "output_faces": record["output_faces"],
                "sampled_symmetric_hausdorff_mm": record[
                    "sampled_symmetric_hausdorff_mm"
                ],
                "sampled_symmetric_hausdorff_normalized": record[
                    "sampled_symmetric_hausdorff_normalized"
                ],
                "index_sha256": record["index_sha256"],
                "artifact": record["artifact"],
                "task_assignment": assignment,
                "static_render": static_render,
                "visual_identity_pass": bool(static_render.get("visual_identity_pass")),
                "semantic_gate_pass": False,
                "eligible": False,
                "dynamic_status": "not_applicable",
                "manual_collision_review_required": True,
            }
            atomic_json(candidate_root / "dynamic.json", payload)
            records.append(payload)
            continue
        baseline = baseline_for_task(args, assignment)
        if baseline.get("success_worlds") is None:
            payload = {
                "format_version": 1,
                "asset": asset,
                "candidate_slug": slug,
                "mcts_config": record["mcts_config"],
                "configured_max_convex_hull": record["configured_max_convex_hull"],
                "part_count": record["part_count"],
                "output_faces": record["output_faces"],
                "sampled_symmetric_hausdorff_mm": record[
                    "sampled_symmetric_hausdorff_mm"
                ],
                "sampled_symmetric_hausdorff_normalized": record[
                    "sampled_symmetric_hausdorff_normalized"
                ],
                "index_sha256": record["index_sha256"],
                "artifact": record["artifact"],
                "task_assignment": assignment,
                "baseline": baseline,
                "static_render": static_render,
                "visual_identity_pass": bool(static_render.get("visual_identity_pass")),
                "semantic_gate_pass": False,
                "eligible": False,
                "dynamic_status": "blocked_by_original_task",
                "manual_collision_review_required": True,
            }
            atomic_json(candidate_root / "dynamic.json", payload)
            records.append(payload)
            continue
        records.append(
            evaluate_candidate(args, record, assignment, baseline, static_render)
        )
        write_reports(args, records, plan)
    report = write_reports(args, records, plan)
    atomic_json(
        args.output_root / "autopilot.done",
        {
            "completed_at_utc": utc_now(),
            "candidate_count": report["candidate_count"],
            "eligible_count": report["eligible_count"],
            "dynamic_pareto_count": report["dynamic_pareto_count"],
            "report": str(args.output_root / "reports/autopilot_report.json"),
        },
    )
    print(json.dumps(json.loads((args.output_root / "autopilot.done").read_text()), indent=2))


if __name__ == "__main__":
    main()
