#!/usr/bin/env python3
"""Build resumable CoACD face-count versus threshold curves for LIBERO assets."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import queue
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


CATEGORIES = (
    "stable_scanned_objects",
    "stable_hope_objects",
    "turbosquid_objects",
)
DEFAULT_THRESHOLDS = (0.04, 0.05, 0.06, 0.071570370225, 0.085, 0.10, 0.12)
CONCAVITY_WARNING_PATTERN = re.compile(
    r"Max concavity\s+([0-9.eE+-]+)", flags=re.IGNORECASE
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValueError(f"mesh scene is empty: {path}")
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"unsupported mesh type for {path}: {type(loaded)}")
    if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
        raise ValueError(f"mesh is empty: {path}")
    return loaded


def visual_mesh_elements(xml_path: Path) -> list[ET.Element]:
    root = ET.parse(xml_path).getroot()
    visual_names: list[str] = []
    for geom in root.findall(".//geom"):
        name = geom.get("mesh")
        if name and geom.get("group") == "1" and name not in visual_names:
            visual_names.append(name)
    assets = {
        element.get("name"): element
        for element in root.findall(".//mesh")
        if element.get("name")
    }
    missing = [name for name in visual_names if name not in assets]
    if missing:
        raise ValueError(f"visual mesh declarations missing in {xml_path}: {missing}")
    if not visual_names:
        raise ValueError(f"no group=1 visual mesh found in {xml_path}")
    return [assets[name] for name in visual_names]


def source_obj(asset_dir: Path, mesh_element: ET.Element) -> Path | None:
    stem = Path(mesh_element.get("file", "")).stem
    for suffix in ("_vis", "_visual"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    candidates = [asset_dir / f"{stem}.obj"]
    if stem == "textured":
        candidates.insert(0, asset_dir / "textured.obj")
    return next((path for path in candidates if path.is_file()), None)


def element_scale(mesh_element: ET.Element) -> np.ndarray:
    values = [float(value) for value in mesh_element.get("scale", "1 1 1").split()]
    if len(values) != 3 or not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError(f"invalid mesh scale: {mesh_element.get('scale')!r}")
    return np.asarray(values, dtype=np.float64)


def compiled_mesh(xml_path: Path, mesh_name: str) -> trimesh.Trimesh:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    if mesh_id < 0:
        raise ValueError(f"compiled mesh {mesh_name!r} not found in {xml_path}")
    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])
    vertices = np.asarray(
        model.mesh_vert[vertex_start : vertex_start + vertex_count],
        dtype=np.float64,
    ).copy()
    faces = np.asarray(
        model.mesh_face[face_start : face_start + face_count],
        dtype=np.int64,
    ).copy()
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def simple_rack_union(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, dict]:
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    solids = list(mesh.split(only_watertight=True))
    if len(solids) != 15 or any(not solid.is_watertight for solid in solids):
        raise ValueError(
            "simple_rack expected 15 watertight solids after texture-seam merge; "
            f"got {len(solids)}"
        )
    available = set(trimesh.boolean.engines_available)
    if "manifold" not in available:
        raise RuntimeError(
            "simple_rack requires manifold3d for boolean union; install "
            "requirements-assets.txt or pass --simple-rack-union"
        )
    union = trimesh.boolean.union(solids, engine="manifold", check_volume=True)
    if not isinstance(union, trimesh.Trimesh) or len(union.faces) == 0:
        raise RuntimeError("simple_rack boolean union returned an empty mesh")
    if not union.is_watertight or len(union.split(only_watertight=True)) != 1:
        raise RuntimeError("simple_rack boolean union is not one watertight solid")
    return union, {
        "method": "merge_texture_seams_then_manifold_boolean_union",
        "input_solids": len(solids),
        "engine": "manifold",
    }


def asset_directories(assets_root: Path) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    for category in CATEGORIES:
        category_root = assets_root / category
        for asset_dir in sorted(category_root.iterdir()):
            if asset_dir.is_dir() and (asset_dir / f"{asset_dir.name}.xml").is_file():
                result.append((category, asset_dir))
    return result


def prepare_asset(
    category: str,
    asset_dir: Path,
    output_path: Path,
    simple_rack_override: Path | None,
) -> dict:
    asset = asset_dir.name
    xml_path = asset_dir / f"{asset}.xml"
    sources: list[dict] = []
    special: dict = {"method": "concatenate_visual_sources"}

    if asset == "simple_rack" and simple_rack_override is not None:
        elements = visual_mesh_elements(xml_path)
        if len(elements) != 1:
            raise ValueError(f"simple_rack expected one visual mesh, got {len(elements)}")
        original_path = source_obj(asset_dir, elements[0])
        if original_path is None:
            raise FileNotFoundError("simple_rack source OBJ not found")
        mesh = load_mesh(simple_rack_override)
        sources.append(
            {
                "path": str(original_path),
                "sha256": sha256_file(original_path),
                "scale": element_scale(elements[0]).tolist(),
                "extracted_from_msh": False,
            }
        )
        special = {
            "method": "provided_boolean_union",
            "union_path": str(simple_rack_override),
            "union_sha256": sha256_file(simple_rack_override),
            "input_solids": 15,
            "engine": "manifold",
        }
    else:
        meshes: list[trimesh.Trimesh] = []
        for element in visual_mesh_elements(xml_path):
            scale = element_scale(element)
            path = source_obj(asset_dir, element)
            if path is None:
                mesh = compiled_mesh(xml_path, element.get("name", ""))
                source_record = {
                    "path": element.get("file"),
                    "sha256": sha256_file(asset_dir / element.get("file", "")),
                    "scale": scale.tolist(),
                    "extracted_from_msh": True,
                }
            else:
                mesh = load_mesh(path)
                mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale
                source_record = {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "scale": scale.tolist(),
                    "extracted_from_msh": False,
                }
            meshes.append(mesh)
            sources.append(source_record)
        mesh = trimesh.util.concatenate(meshes)
        if asset == "simple_rack":
            mesh, special = simple_rack_union(mesh)

    mesh.remove_unreferenced_vertices()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path, file_type="obj")
    return {
        "asset": asset,
        "category": category,
        "xml": str(xml_path),
        "xml_sha256": sha256_file(xml_path),
        "sources": sources,
        "preprocess": special,
        "canonical_input": str(output_path),
        "canonical_sha256": sha256_file(output_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "bounds": np.asarray(mesh.bounds, dtype=float).tolist(),
    }


def prepare_inventory(args: argparse.Namespace) -> dict:
    assets_root = args.repo_root / "LIBERO/libero/libero/assets"
    inputs_root = args.artifact_root / "inputs"
    records_root = args.artifact_root / "input_records"
    directories = asset_directories(assets_root)
    records: list[dict] = []
    for category, asset_dir in directories:
        asset = asset_dir.name
        output_path = inputs_root / f"{asset}.obj"
        record_path = records_root / f"{asset}.json"
        if output_path.is_file() and record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("canonical_sha256") == sha256_file(output_path):
                records.append(record)
                continue
        record = prepare_asset(
            category,
            asset_dir,
            output_path,
            args.simple_rack_union,
        )
        record["canonical_input"] = str(output_path.relative_to(args.artifact_root))
        atomic_json(record_path, record)
        records.append(record)
        print(
            f"prepared {asset}: sources={len(record['sources'])} "
            f"faces={record['faces']} watertight={record['watertight']} "
            f"method={record['preprocess']['method']}",
            flush=True,
        )
    payload = {
        "format_version": 1,
        "created_at_utc": utc_now(),
        "scope": "LIBERO object asset directories in stable-scanned, HOPE, and TurboSquid collections",
        "asset_count": len(records),
        "assets": sorted(records, key=lambda item: item["asset"]),
    }
    atomic_json(args.artifact_root / "inventory.json", payload)
    return payload


def threshold_slug(value: float) -> str:
    return f"t{value:.8f}".rstrip("0").rstrip(".")


def parse_concavity_warning(log_path: Path) -> float | None:
    """Return CoACD's hull-cap warning value, not an achieved mesh metric.

    CoACD 1.0.11 only emits ``Max concavity`` while considering the next merge
    after a max-convex-hull constraint intervenes.  It is therefore useful as
    a cap-warning diagnostic, but must not be plotted as the actual concavity
    of the returned decomposition.
    """
    if not log_path.is_file():
        return None
    values = [
        float(match)
        for match in CONCAVITY_WARNING_PATTERN.findall(
            log_path.read_text(encoding="utf-8", errors="replace")
        )
    ]
    return max(values) if values else None


def output_metrics(output_root: Path) -> dict:
    index = json.loads((output_root / "index.json").read_text(encoding="utf-8"))
    assets = index.get("assets", [])
    if len(assets) != 1:
        raise ValueError(f"expected one output asset in {output_root}/index.json")
    record = assets[0]
    return {
        "part_count": int(record["part_count"]),
        "convex_repair_count": int(record.get("convex_repair_count", 0)),
        "raw_output_faces": int(record.get("raw_output_faces", record["output_faces"])),
        "output_faces": int(record["output_faces"]),
        "output_vertices": int(record["output_vertices"]),
        "elapsed_seconds": float(record["elapsed_seconds"]),
        "index_sha256": sha256_file(output_root / "index.json"),
        "coacd_parameters": record.get("parameters", {}),
    }


def configured_threshold_value(record: dict) -> float:
    if record.get("real_metric"):
        value = record.get("configured_real_threshold_m", record.get("nominal_threshold"))
    else:
        value = record.get(
            "configured_normalized_threshold", record.get("nominal_threshold")
        )
    if value is None:
        raise ValueError(f"record has no configured threshold: {record.get('asset')}")
    return float(value)


def record_matches_request(
    record: dict, args: argparse.Namespace, asset: dict, threshold: float
) -> bool:
    return (
        record.get("status") == "success"
        and record.get("input_sha256") == asset["canonical_sha256"]
        and bool(record.get("real_metric", False)) == args.real_metric
        and math.isclose(
            configured_threshold_value(record), threshold, rel_tol=0.0, abs_tol=1e-12
        )
        and int(record.get("configured_max_convex_hull", -1))
        == args.max_convex_hull
        and int(record.get("configured_mcts_max_depth", -1)) == args.mcts_max_depth
        and int(record.get("configured_mcts_nodes", -1)) == args.mcts_nodes
        and int(record.get("configured_mcts_iterations", -1))
        == args.mcts_iterations
    )


def job_command(
    args: argparse.Namespace,
    input_path: Path,
    output_root: Path,
    threshold: float,
    cpu_affinity: str,
) -> list[str]:
    command: list[str] = []
    if cpu_affinity:
        command += ["taskset", "-c", cpu_affinity]
    command += [
        "nice",
        "-n",
        str(args.nice),
        str(args.asset_python),
        str(args.repo_root / "scripts/coacd_asset_pipeline.py"),
        "--input",
        str(input_path),
        "--output-root",
        str(output_root),
        "--threshold",
        str(threshold),
        "--max-convex-hull",
        str(args.max_convex_hull),
        "--mcts-max-depth",
        str(args.mcts_max_depth),
        "--mcts-nodes",
        str(args.mcts_nodes),
        "--mcts-iterations",
        str(args.mcts_iterations),
        "--preprocess-resolution",
        str(args.preprocess_resolution),
        "--resolution",
        str(args.resolution),
        "--decimate",
        "--max-ch-vertex",
        str(args.max_ch_vertex),
        "--seed",
        str(args.seed),
    ]
    if args.pca:
        command.append("--pca")
    if args.real_metric:
        command.append("--real-metric")
    if args.allow_experimental_mcts_nodes:
        command.append("--allow-experimental-mcts-nodes")
    if args.repair_numerical_convexity:
        command.append("--repair-numerical-convexity")
    return command


def all_jobs(inventory: dict, thresholds: list[float]) -> list[tuple[dict, float]]:
    assets = sorted(
        inventory["assets"],
        key=lambda item: (item["asset"] != "simple_rack", item["asset"]),
    )
    return [
        (asset, threshold)
        for asset in assets
        for threshold in thresholds
    ]


def progress_payload(
    args: argparse.Namespace,
    inventory: dict,
    thresholds: list[float],
) -> dict:
    success = 0
    failed = 0
    for asset, threshold in all_jobs(inventory, thresholds):
        path = (
            args.artifact_root
            / "records"
            / asset["asset"]
            / f"{threshold_slug(threshold)}.json"
        )
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record_matches_request(record, args, asset, threshold):
            success += 1
        else:
            failed += 1
    total = len(inventory["assets"]) * len(thresholds)
    return {
        "updated_at_utc": utc_now(),
        "assets": len(inventory["assets"]),
        "thresholds": thresholds,
        "planned_jobs": total,
        "successes": success,
        "failures": failed,
        "pending": total - success - failed,
    }


def archive_failed_attempt(args: argparse.Namespace, record_path: Path, record: dict) -> Path:
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    history = (
        args.artifact_root
        / "retry_history"
        / record["asset"]
        / threshold_slug(float(record["nominal_threshold"]))
        / timestamp
    )
    history.mkdir(parents=True)
    shutil.copy2(record_path, history / "record.json")
    log_path = Path(record.get("log", ""))
    if log_path.is_file():
        shutil.copy2(log_path, history / "run.log")
    atomic_json(
        history / "archive_manifest.json",
        {
            "archived_at_utc": utc_now(),
            "source_record": str(record_path),
            "source_log": str(log_path),
            "reason": "preserved before --retry-failures rerun",
        },
    )
    return history


def curve_record(
    args: argparse.Namespace,
    asset: dict,
    threshold: float,
    output_root: Path,
    log_path: Path,
    returncode: int,
) -> dict:
    record = {
        "asset": asset["asset"],
        "category": asset["category"],
        "input_faces": asset["faces"],
        "input_sha256": asset["canonical_sha256"],
        "nominal_threshold": threshold,
        "configured_threshold_value": threshold,
        "configured_threshold_unit": "meters" if args.real_metric else "normalized",
        "configured_real_threshold_m": threshold if args.real_metric else None,
        "configured_normalized_threshold": None if args.real_metric else threshold,
        "real_metric": args.real_metric,
        "repair_numerical_convexity": args.repair_numerical_convexity,
        "configured_max_convex_hull": args.max_convex_hull,
        "configured_mcts_max_depth": args.mcts_max_depth,
        "configured_mcts_nodes": args.mcts_nodes,
        "configured_mcts_iterations": args.mcts_iterations,
        "allow_experimental_mcts_nodes": args.allow_experimental_mcts_nodes,
        "coacd_next_merge_concavity_warning": parse_concavity_warning(log_path),
        "output_root": str(output_root),
        "log": str(log_path),
        "returncode": returncode,
        "created_at_utc": utc_now(),
        "status": "failed",
    }
    if returncode == 0 and (output_root / "index.json").is_file():
        record.update(output_metrics(output_root))
        parameters = record["coacd_parameters"]
        if bool(parameters.get("real_metric", False)) != args.real_metric:
            record["error"] = "CoACD index real_metric differs from requested mode"
            return record
        if not math.isclose(
            float(parameters.get("threshold", math.nan)),
            threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            record["error"] = "CoACD index threshold differs from requested value"
            return record
        record["max_convex_hull_reached"] = (
            record["part_count"] >= args.max_convex_hull
        )
        record["status"] = "success"
    return record


def run_curve_job(
    args: argparse.Namespace,
    asset: dict,
    threshold: float,
    index: int,
    total: int,
    cpu_affinity: str,
) -> dict:
    slug = threshold_slug(threshold)
    record_path = args.artifact_root / "records" / asset["asset"] / f"{slug}.json"
    output_root = args.artifact_root / "coacd" / asset["asset"] / slug
    log_path = args.artifact_root / "logs" / asset["asset"] / f"{slug}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # A subprocess may have atomically published output after its parent runner
    # was interrupted but before the per-point record was written. Recover that
    # completed work without rerunning or deleting it.
    if (output_root / "index.json").is_file():
        record = curve_record(args, asset, threshold, output_root, log_path, 0)
        if record.get("status") != "success":
            record["error"] = (
                "existing output parameters differ from this run; preserve it and "
                "use a new artifact root"
            )
            atomic_json(record_path, record)
            return record
        record["recovered_existing_output"] = True
        atomic_json(record_path, record)
        print(
            f"[{index}/{total}] recovered {asset['asset']} {slug} "
            f"faces={record.get('output_faces')}",
            flush=True,
        )
        return record

    command = job_command(
        args,
        args.artifact_root / asset["canonical_input"],
        output_root,
        threshold,
        cpu_affinity,
    )
    print(
        f"[{index}/{total}] running {asset['asset']} {slug} on CPU {cpu_affinity}",
        flush=True,
    )
    if output_root.exists():
        record = curve_record(args, asset, threshold, output_root, log_path, 1)
        record["error"] = "output root exists without index.json; preserved for inspection"
        atomic_json(record_path, record)
        return record

    with log_path.open("w", encoding="utf-8") as stream:
        stream.write(f"# started {utc_now()}\n# command: {command!r}\n")
        stream.flush()
        process = subprocess.run(
            command,
            cwd=args.repo_root,
            env={
                **os.environ,
                "OMP_NUM_THREADS": str(args.omp_threads),
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OMP_WAIT_POLICY": "PASSIVE",
            },
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        stream.write(f"# exited {process.returncode} at {utc_now()}\n")
    record = curve_record(
        args,
        asset,
        threshold,
        output_root,
        log_path,
        process.returncode,
    )
    atomic_json(record_path, record)
    print(
        f"  status={record['status']} threshold={threshold} "
        f"cap_warning={record['coacd_next_merge_concavity_warning']} "
        f"faces={record.get('output_faces')}",
        flush=True,
    )
    return record


def generate(args: argparse.Namespace, inventory: dict) -> int:
    thresholds = list(args.thresholds)
    lock_path = args.artifact_root / ".curve_generate.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another curve generator owns {lock_path}") from exc

        jobs = all_jobs(inventory, thresholds)
        if args.assets:
            requested = set(args.assets)
            known = {asset["asset"] for asset in inventory["assets"]}
            unknown = sorted(requested - known)
            if unknown:
                raise ValueError(f"unknown --assets values: {unknown}")
            jobs = [job for job in jobs if job[0]["asset"] in requested]
        if args.max_jobs is not None:
            jobs = jobs[: args.max_jobs]
        pending_jobs: list[tuple[int, dict, float]] = []
        for index, (asset, threshold) in enumerate(jobs, start=1):
            slug = threshold_slug(threshold)
            record_path = args.artifact_root / "records" / asset["asset"] / f"{slug}.json"
            if record_path.is_file():
                existing = json.loads(record_path.read_text(encoding="utf-8"))
                if existing.get("status") == "success":
                    if record_matches_request(existing, args, asset, threshold):
                        print(
                            f"[{index}/{len(jobs)}] keeping {asset['asset']} {slug}",
                            flush=True,
                        )
                        continue
                    raise RuntimeError(
                        f"existing successful record uses different parameters: "
                        f"{record_path}; use a new artifact root"
                    )
                if not args.retry_failures:
                    print(
                        f"[{index}/{len(jobs)}] keeping failed {asset['asset']} {slug}",
                        flush=True,
                    )
                    continue
                history = archive_failed_attempt(args, record_path, existing)
                print(
                    f"[{index}/{len(jobs)}] archived failed attempt at {history}",
                    flush=True,
                )
            pending_jobs.append((index, asset, threshold))

        affinities: queue.Queue[str] = queue.Queue()
        for cpu_affinity in args.cpu_affinities:
            affinities.put(cpu_affinity)
        progress_lock = threading.Lock()

        def run_with_affinity(job: tuple[int, dict, float]) -> dict:
            cpu_affinity = affinities.get()
            try:
                return run_curve_job(
                    args,
                    job[1],
                    job[2],
                    job[0],
                    len(jobs),
                    cpu_affinity,
                )
            finally:
                affinities.put(cpu_affinity)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(args.cpu_affinities)
        ) as executor:
            futures = [executor.submit(run_with_affinity, job) for job in pending_jobs]
            for future in concurrent.futures.as_completed(futures):
                future.result()
                with progress_lock:
                    atomic_json(
                        args.artifact_root / "progress.json",
                        progress_payload(args, inventory, thresholds),
                    )

    progress = progress_payload(args, inventory, thresholds)
    atomic_json(args.artifact_root / "progress.json", progress)
    marker = "generation.done" if progress["pending"] == 0 and progress["failures"] == 0 else "generation.incomplete"
    other_marker = args.artifact_root / (
        "generation.incomplete" if marker == "generation.done" else "generation.done"
    )
    if other_marker.exists():
        resolved = other_marker.with_name(
            f"{other_marker.name}.superseded.{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
        )
        os.replace(other_marker, resolved)
    (args.artifact_root / marker).write_text(
        json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0 if progress["failures"] == 0 else 1


def load_records(args: argparse.Namespace, inventory: dict) -> list[dict]:
    assets = {record["asset"]: record for record in inventory["assets"]}
    visual_assessments: dict[tuple[str, str], dict] = {}
    for path in sorted((args.artifact_root / "visual_checks").glob("*/assessment.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        asset_name = payload.get("asset")
        for inspection in payload.get("inspections", []):
            threshold = inspection.get("threshold")
            if asset_name and threshold is not None:
                visual_assessments[(asset_name, threshold_slug(float(threshold)))] = {
                    **inspection,
                    "assessment": str(path),
                    "evidence": str(path.parent / inspection["evidence"]),
                }
    records: list[dict] = []
    for path in sorted((args.artifact_root / "records").glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        # Normalize the two smoke records written before the reporting
        # semantics were corrected. Preserve the files themselves as provenance.
        record.setdefault("real_metric", False)
        threshold = configured_threshold_value(record)
        record["configured_threshold_value"] = threshold
        record["configured_threshold_unit"] = (
            "meters" if record["real_metric"] else "normalized"
        )
        record.setdefault(
            "configured_real_threshold_m", threshold if record["real_metric"] else None
        )
        record.setdefault(
            "configured_normalized_threshold",
            None if record["real_metric"] else threshold,
        )
        if bool(record["real_metric"]) != args.real_metric:
            raise RuntimeError(
                f"artifact root mixes real_metric modes at {path}; use a new root"
            )
        record.setdefault("convex_repair_count", 0)
        record.setdefault("raw_output_faces", record.get("output_faces"))
        record.setdefault(
            "repair_numerical_convexity", bool(record["convex_repair_count"])
        )
        legacy_value = record.pop("actual_max_concavity", None)
        if legacy_value is not None:
            record["legacy_mislabelled_concavity_warning"] = legacy_value
        record["coacd_next_merge_concavity_warning"] = parse_concavity_warning(
            Path(record["log"])
        )
        if record.get("part_count") is not None:
            record["max_convex_hull_reached"] = (
                int(record["part_count"]) >= args.max_convex_hull
            )
        assessment = visual_assessments.get(
            (record["asset"], threshold_slug(float(threshold)))
        )
        if assessment is not None:
            record["visual_check_result"] = assessment["result"]
            record["visual_check_evidence"] = assessment["evidence"]
            record["visual_check_reason"] = assessment.get("reason")
        record["preprocess"] = assets[record["asset"]]["preprocess"]
        records.append(record)
    return records


def write_reports(args: argparse.Namespace, inventory: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reports = args.artifact_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    records = load_records(args, inventory)
    successful = [record for record in records if record.get("status") == "success"]
    fields = [
        "asset",
        "category",
        "nominal_threshold",
        "configured_threshold_value",
        "configured_threshold_unit",
        "configured_real_threshold_m",
        "configured_normalized_threshold",
        "real_metric",
        "max_convex_hull_reached",
        "coacd_next_merge_concavity_warning",
        "repair_numerical_convexity",
        "convex_repair_count",
        "raw_output_faces",
        "visual_check_result",
        "visual_check_evidence",
        "visual_check_reason",
        "input_faces",
        "part_count",
        "output_faces",
        "output_vertices",
        "elapsed_seconds",
        "input_sha256",
        "index_sha256",
    ]
    with (reports / "curve_points.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(successful)
    atomic_json(
        reports / "curve_points.json",
        {
            "format_version": 1,
            "created_at_utc": utc_now(),
            "records": records,
        },
    )
    atomic_json(
        reports / "methodology.json",
        {
            "format_version": 1,
            "created_at_utc": utc_now(),
            "x_axis": (
                "configured_real_threshold_m"
                if args.real_metric
                else "configured_normalized_threshold"
            ),
            "x_axis_semantics": (
                "Exact threshold passed to CoACD 1.0.11; meters when "
                "real_metric=True and normalized concavity otherwise. "
                "CoACD does not expose achieved final concavity through its public API."
            ),
            "warning_semantics": (
                "coacd_next_merge_concavity_warning is parsed from CoACD's "
                "hull-cap warning and is not an achieved-output metric"
            ),
            "visual_assessment_semantics": (
                "Red x markers are manually rejected collision geometries with "
                "reproducible multi-view evidence under visual_checks"
            ),
            "numerical_convexity_repair": (
                "Default-off exact convex-hull repair may be used only for "
                "watertight near-convex parts that pass the fixed fail-closed "
                "limits recorded in each CoACD asset manifest"
            ),
            "thresholds": list(args.thresholds),
            "real_metric": args.real_metric,
            "max_convex_hull": args.max_convex_hull,
            "mcts_max_depth": args.mcts_max_depth,
            "mcts_nodes": args.mcts_nodes,
            "mcts_iterations": args.mcts_iterations,
            "preprocess_resolution": args.preprocess_resolution,
            "hausdorff_resolution": args.resolution,
            "pca": args.pca,
            "max_ch_vertex": args.max_ch_vertex,
            "seed": args.seed,
        },
    )

    by_asset: dict[str, list[dict]] = {}
    for record in successful:
        by_asset.setdefault(record["asset"], []).append(record)

    threshold_label = (
        "Configured physical concavity threshold (m)"
        if args.real_metric
        else "Configured normalized concavity threshold"
    )

    category_names = {
        "stable_scanned_objects": "Stable scanned",
        "stable_hope_objects": "HOPE",
        "turbosquid_objects": "TurboSquid",
    }
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), constrained_layout=True)
    for axis, category in zip(axes, CATEGORIES):
        names = [
            item["asset"]
            for item in inventory["assets"]
            if item["category"] == category
        ]
        colors = plt.cm.tab20(np.linspace(0, 1, max(1, len(names))))
        for color, name in zip(colors, names):
            points = sorted(
                by_asset.get(name, []),
                key=lambda item: item["configured_threshold_value"],
            )
            if not points:
                continue
            axis.plot(
                [item["configured_threshold_value"] for item in points],
                [item["output_faces"] for item in points],
                marker="o",
                markersize=4,
                linewidth=1.3,
                label=name,
                color=color,
            )
            rejected = [
                item
                for item in points
                if str(item.get("visual_check_result", "")).startswith("fail_")
            ]
            if rejected:
                axis.scatter(
                    [item["configured_threshold_value"] for item in rejected],
                    [item["output_faces"] for item in rejected],
                    marker="x",
                    s=38,
                    linewidths=1.6,
                    color="#c62828",
                    zorder=5,
                )
        axis.set_title(category_names[category])
        axis.set_xlabel(threshold_label)
        axis.set_ylabel("Total output faces")
        axis.grid(True, alpha=0.25)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, fontsize=7, ncol=2, frameon=False)
    fig.suptitle(
        "LIBERO object assets: CoACD output faces vs configured threshold\n"
        f"hulls<={args.max_convex_hull}, depth={args.mcts_max_depth}, "
        f"nodes={args.mcts_nodes}, iterations={args.mcts_iterations}, "
        f"PCA={args.pca}, real_metric={args.real_metric}, max_ch_vertex={args.max_ch_vertex}",
        fontsize=15,
    )
    fig.savefig(
        reports / "all_assets_faces_vs_configured_threshold_overview.png",
        dpi=180,
    )
    plt.close(fig)

    names = [item["asset"] for item in inventory["assets"]]
    columns = 6
    rows = math.ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(24, 3.4 * rows), constrained_layout=True)
    for axis, name in zip(np.asarray(axes).flat, names):
        points = sorted(
            by_asset.get(name, []),
            key=lambda item: item["configured_threshold_value"],
        )
        if points:
            axis.plot(
                [item["configured_threshold_value"] for item in points],
                [item["output_faces"] for item in points],
                marker="o",
                linewidth=1.2,
                color="#176b5b",
            )
            rejected = [
                item
                for item in points
                if str(item.get("visual_check_result", "")).startswith("fail_")
            ]
            if rejected:
                axis.scatter(
                    [item["configured_threshold_value"] for item in rejected],
                    [item["output_faces"] for item in rejected],
                    marker="x",
                    s=42,
                    linewidths=1.7,
                    color="#c62828",
                    zorder=5,
                )
            for item in points:
                axis.annotate(
                    (
                        f"{item['output_faces']} cap"
                        if item.get("coacd_next_merge_concavity_warning") is not None
                        else f"{item['output_faces']}"
                    ),
                    (item["configured_threshold_value"], item["output_faces"]),
                    fontsize=6,
                    xytext=(2, 3),
                    textcoords="offset points",
                )
        else:
            axis.text(0.5, 0.5, "pending / failed", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(name, fontsize=9)
        axis.grid(True, alpha=0.2)
        axis.tick_params(labelsize=7)
    for axis in np.asarray(axes).flat[len(names) :]:
        axis.set_visible(False)
    fig.supxlabel(threshold_label)
    fig.supylabel("Total output faces")
    fig.suptitle(
        "LIBERO CoACD threshold curves (label = faces; cap = warning; red x = visual reject)",
        fontsize=15,
    )
    fig.savefig(
        reports / "all_assets_faces_vs_configured_threshold_detail.png",
        dpi=180,
    )
    plt.close(fig)
    print(f"wrote reports to {reports}")


def write_hausdorff_reports(args: argparse.Namespace, inventory: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from coacd_surface_metrics import ALGORITHM, measure_surface_hausdorff

    reports = args.artifact_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    records = [
        record
        for record in load_records(args, inventory)
        if record.get("status") == "success"
    ]
    enriched = []
    for index, record in enumerate(records, start=1):
        slug = threshold_slug(configured_threshold_value(record))
        cache_path = args.artifact_root / "hausdorff" / record["asset"] / f"{slug}.json"
        metric = None
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("algorithm") == ALGORITHM
                and cached.get("artifact_index_sha256") == record["index_sha256"]
                and cached.get("surface_samples_per_direction")
                == args.hausdorff_samples
                and cached.get("vertex_sample_cap_per_direction")
                == args.hausdorff_vertex_samples
                and cached.get("seed") == args.hausdorff_seed
            ):
                metric = cached
        if metric is None:
            print(
                f"[{index}/{len(records)}] Hausdorff {record['asset']} {slug}",
                flush=True,
            )
            metric = measure_surface_hausdorff(
                args.artifact_root / "inputs" / f"{record['asset']}.obj",
                Path(record["output_root"]),
                scale=(1.0, 1.0, 1.0),
                surface_samples=args.hausdorff_samples,
                vertex_samples=args.hausdorff_vertex_samples,
                seed=args.hausdorff_seed,
            )
            atomic_json(cache_path, metric)
        enriched.append(
            {
                **record,
                "sampled_symmetric_hausdorff": metric[
                    "sampled_symmetric_hausdorff"
                ],
                "sampled_symmetric_hausdorff_normalized": metric[
                    "sampled_symmetric_hausdorff_normalized"
                ],
                "sampled_symmetric_hausdorff_mm": metric[
                    "sampled_symmetric_hausdorff_mm"
                ],
                "source_to_candidate_max": metric["source_to_candidate"]["max"],
                "candidate_to_source_max": metric["candidate_to_source"]["max"],
                "hausdorff_artifact": str(cache_path),
            }
        )

    fields = [
        "asset",
        "category",
        "configured_threshold_value",
        "configured_threshold_unit",
        "configured_real_threshold_m",
        "configured_normalized_threshold",
        "part_count",
        "output_faces",
        "sampled_symmetric_hausdorff",
        "sampled_symmetric_hausdorff_normalized",
        "sampled_symmetric_hausdorff_mm",
        "source_to_candidate_max",
        "candidate_to_source_max",
        "on_quality_complexity_pareto",
        "index_sha256",
        "hausdorff_artifact",
    ]
    by_asset: dict[str, list[dict]] = {}
    for record in enriched:
        by_asset.setdefault(record["asset"], []).append(record)
    for points in by_asset.values():
        for record in points:
            record["on_quality_complexity_pareto"] = not any(
                other is not record
                and other["part_count"] <= record["part_count"]
                and other["sampled_symmetric_hausdorff_normalized"]
                <= record["sampled_symmetric_hausdorff_normalized"]
                and (
                    other["part_count"] < record["part_count"]
                    or other["sampled_symmetric_hausdorff_normalized"]
                    < record["sampled_symmetric_hausdorff_normalized"]
                )
                for other in points
            )
    with (reports / "hull_count_vs_hausdorff.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(enriched)
    atomic_json(
        reports / "hull_count_vs_hausdorff.json",
        {
            "format_version": 1,
            "created_at_utc": utc_now(),
            "quality_metric": {
                "algorithm": ALGORITHM,
                "surface_samples_per_direction": args.hausdorff_samples,
                "vertex_sample_cap_per_direction": args.hausdorff_vertex_samples,
                "seed": args.hausdorff_seed,
            },
            "pareto_definition": (
                "per asset, minimize output convex hull count and sampled "
                "symmetric Hausdorff error"
            ),
            "records": enriched,
        },
    )

    names = [item["asset"] for item in inventory["assets"]]
    columns = 6
    rows = math.ceil(len(names) / columns)
    from matplotlib.ticker import MaxNLocator

    threshold_values = np.asarray(
        [item["configured_threshold_value"] for item in enriched],
        dtype=np.float64,
    )
    color_norm = matplotlib.colors.Normalize(
        vmin=float(threshold_values.min()), vmax=float(threshold_values.max())
    )
    color_map = matplotlib.colormaps["viridis"]
    for field, unit, filename in (
        (
            "sampled_symmetric_hausdorff_mm",
            "Sampled symmetric Hausdorff (mm)",
            "all_assets_hull_count_vs_hausdorff_mm.png",
        ),
        (
            "sampled_symmetric_hausdorff_normalized",
            "Hausdorff / source bbox diagonal",
            "all_assets_hull_count_vs_hausdorff_normalized.png",
        ),
    ):
        fig, axes = plt.subplots(
            rows, columns, figsize=(24, 3.5 * rows), constrained_layout=True
        )
        for axis, name in zip(np.asarray(axes).flat, names):
            points = sorted(
                by_asset.get(name, []),
                key=lambda item: item["configured_threshold_value"],
            )
            if points:
                axis.scatter(
                    [item["part_count"] for item in points],
                    [item[field] for item in points],
                    c=[item["configured_threshold_value"] for item in points],
                    cmap=color_map,
                    norm=color_norm,
                    s=22,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                )
                frontier = sorted(
                    [
                        item
                        for item in points
                        if item["on_quality_complexity_pareto"]
                    ],
                    key=lambda item: (item["part_count"], item[field]),
                )
                axis.plot(
                    [item["part_count"] for item in frontier],
                    [item[field] for item in frontier],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.5,
                    color="#c23b22",
                    zorder=4,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "pending / failed",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            axis.set_title(name, fontsize=9)
            axis.grid(True, alpha=0.2)
            axis.tick_params(labelsize=7)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        for axis in np.asarray(axes).flat[len(names) :]:
            axis.set_visible(False)
        fig.supxlabel("Output convex hull count")
        fig.supylabel(unit)
        fig.suptitle(
            "LIBERO CoACD: measured surface error vs output hull count\n"
            "raw points colored by configured threshold; red line = per-asset Pareto frontier",
            fontsize=15,
        )
        colorbar = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=color_norm, cmap=color_map),
            ax=list(np.asarray(axes).flat),
            shrink=0.72,
            pad=0.012,
        )
        colorbar.set_label(
            "Configured physical threshold (m)"
            if args.real_metric
            else "Configured normalized threshold"
        )
        fig.savefig(reports / filename, dpi=180)
        plt.close(fig)
    print(f"wrote Hausdorff reports to {reports}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("prepare", "generate", "report", "hausdorff-report", "all"),
        required=True,
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--asset-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--simple-rack-union", type=Path)
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument(
        "--real-metric", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--max-convex-hull", type=int, default=20)
    parser.add_argument("--mcts-max-depth", type=int, default=5)
    parser.add_argument("--mcts-nodes", type=int, default=40)
    parser.add_argument("--allow-experimental-mcts-nodes", action="store_true")
    parser.add_argument("--mcts-iterations", type=int, default=250)
    parser.add_argument("--preprocess-resolution", type=int, default=50)
    parser.add_argument("--resolution", type=int, default=2000)
    parser.add_argument("--max-ch-vertex", type=int, default=64)
    parser.add_argument("--hausdorff-samples", type=int, default=5_000)
    parser.add_argument("--hausdorff-vertex-samples", type=int, default=5_000)
    parser.add_argument("--hausdorff-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pca", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--repair-numerical-convexity", action="store_true")
    parser.add_argument("--cpu-affinity", default="0-3")
    parser.add_argument("--cpu-affinities", nargs="+")
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--nice", type=int, default=10)
    parser.add_argument("--assets", nargs="+")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    args.repo_root = args.repo_root.expanduser().resolve()
    args.artifact_root = args.artifact_root.expanduser().resolve()
    args.asset_python = args.asset_python.expanduser().resolve()
    if args.simple_rack_union is not None:
        args.simple_rack_union = args.simple_rack_union.expanduser().resolve()
    if len(set(args.thresholds)) != len(args.thresholds) or any(value <= 0 for value in args.thresholds):
        parser.error("--thresholds must be unique positive values")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if args.mcts_nodes > 40 and not args.allow_experimental_mcts_nodes:
        parser.error(
            "--mcts-nodes above 40 requires --allow-experimental-mcts-nodes"
        )
    if args.hausdorff_samples < 100 or args.hausdorff_vertex_samples < 1:
        parser.error("Hausdorff sample counts are invalid")
    if args.hausdorff_seed < 0:
        parser.error("--hausdorff-seed must be nonnegative")
    if args.cpu_affinities is None:
        args.cpu_affinities = [args.cpu_affinity]
    if not args.cpu_affinities or any(not value for value in args.cpu_affinities):
        parser.error("--cpu-affinities must contain non-empty taskset CPU lists")
    if len(set(args.cpu_affinities)) != len(args.cpu_affinities):
        parser.error("--cpu-affinities values must be unique")
    return args


def main() -> None:
    args = parse_args()
    args.artifact_root.mkdir(parents=True, exist_ok=True)
    if args.mode in ("prepare", "all"):
        inventory = prepare_inventory(args)
    else:
        inventory_path = args.artifact_root / "inventory.json"
        if not inventory_path.is_file():
            raise FileNotFoundError(f"prepare inventory first: {inventory_path}")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    exit_code = 0
    if args.mode in ("generate", "all"):
        exit_code = generate(args, inventory)
    if args.mode in ("report", "all"):
        write_reports(args, inventory)
    if args.mode in ("hausdorff-report", "all"):
        write_hausdorff_reports(args, inventory)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
