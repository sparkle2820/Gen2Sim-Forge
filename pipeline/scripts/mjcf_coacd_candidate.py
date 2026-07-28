#!/usr/bin/env python3
"""Build a self-contained MJCF candidate from recorded CoACD output."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

SCHEMA_VERSION = 1
PHYSICAL_GEOM_ATTRIBUTES = (
    "contype",
    "conaffinity",
    "condim",
    "priority",
    "friction",
    "solmix",
    "solref",
    "solimp",
    "margin",
    "gap",
    "density",
    "rgba",
    "fluidshape",
    "fluidcoef",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def load_coacd_asset(coacd_root: Path, asset_name: str | None) -> tuple[dict, Path]:
    index_path = coacd_root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"CoACD index does not exist: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("schema_version") != 1:
        raise ValueError(f"unsupported CoACD schema: {index.get('schema_version')}")
    records = index.get("assets", [])
    if asset_name is None:
        if len(records) != 1:
            raise ValueError(
                "CoACD output contains multiple assets; select one with --asset"
            )
        record = records[0]
    else:
        matches = [record for record in records if record.get("asset") == asset_name]
        if len(matches) != 1:
            raise ValueError(f"CoACD asset not found or ambiguous: {asset_name}")
        record = matches[0]

    record_asset = record.get("asset", "")
    if not record_asset or Path(record_asset).name != record_asset:
        raise ValueError(f"unsafe asset name in manifest: {record_asset!r}")
    assets_root = (coacd_root / "assets").resolve()
    asset_dir = (assets_root / record_asset).resolve()
    if asset_dir.parent != assets_root:
        raise ValueError(f"CoACD asset escapes assets directory: {record_asset!r}")
    for part in record.get("parts", []):
        filename = part.get("file", "")
        if not filename or Path(filename).name != filename:
            raise ValueError(f"unsafe part filename in manifest: {filename!r}")
        path = (asset_dir / filename).resolve()
        if path.parent != asset_dir or not path.is_file():
            raise FileNotFoundError(f"CoACD part does not exist: {path}")
        if sha256_file(path) != part.get("sha256"):
            raise ValueError(f"CoACD part hash mismatch: {path}")
    if len(record.get("parts", [])) != record.get("part_count"):
        raise ValueError("CoACD manifest part count is inconsistent")
    return record, index_path


def collision_geoms(body: ET.Element, group: int) -> list[ET.Element]:
    selected = []
    for child in body:
        if child.tag != "geom" or int(child.get("group", "0")) != group:
            continue
        contype = int(child.get("contype", "1"))
        conaffinity = int(child.get("conaffinity", "1"))
        if contype or conaffinity:
            selected.append(child)
    return selected


def shared_physical_attributes(geoms: list[ET.Element], group: int) -> dict[str, str]:
    if any("mass" in geom.attrib for geom in geoms):
        raise ValueError(
            "source collision geom uses per-geom mass; automatic replacement would "
            "multiply it across convex parts"
        )
    attributes = {"group": str(group)}
    first = geoms[0]
    for key in PHYSICAL_GEOM_ATTRIBUTES:
        values = {geom.get(key) for geom in geoms}
        if len(values) > 1:
            raise ValueError(
                f"source collision geoms disagree on {key!r}; split the asset or "
                "prepare the candidate manually"
            )
        value = first.get(key)
        if value is not None:
            attributes[key] = value
    return attributes


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return cleaned or "asset"


def body_inertial_record(model: mujoco.MjModel, body_name: str) -> dict:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"compiled MJCF has no body named {body_name!r}")
    return {
        "mass": float(model.body_mass[body_id]),
        "pos": model.body_ipos[body_id].astype(float).tolist(),
        "quat": model.body_iquat[body_id].astype(float).tolist(),
        "diaginertia": model.body_inertia[body_id].astype(float).tolist(),
    }


def format_vector(values: list[float]) -> str:
    return " ".join(f"{value:.17g}" for value in values)


def validate_translation(values) -> tuple[float, float, float]:
    translation = tuple(float(value) for value in values)
    if len(translation) != 3 or not all(math.isfinite(value) for value in translation):
        raise ValueError("translation requires three finite values")
    return translation


def inertial_max_delta(first: dict, second: dict) -> float:
    values = [abs(first["mass"] - second["mass"])]
    for key in ("pos", "quat", "diaginertia"):
        values.extend(abs(a - b) for a, b in zip(first[key], second[key]))
    return max(values)


def freeze_inertia(body: ET.Element, inertial: dict) -> bool:
    if body.find("inertial") is not None:
        return False
    if inertial["mass"] <= 0 or any(value <= 0 for value in inertial["diaginertia"]):
        raise ValueError("source body has no positive compiled mass and diagonal inertia")
    body.insert(
        0,
        ET.Element(
            "inertial",
            {
                "mass": f"{inertial['mass']:.17g}",
                "pos": format_vector(inertial["pos"]),
                "quat": format_vector(inertial["quat"]),
                "diaginertia": format_vector(inertial["diaginertia"]),
            },
        ),
    )
    return True


def rewrite_candidate(
    candidate_mjcf: Path,
    coacd_root: Path,
    record: dict,
    body_name: str,
    collision_group: int,
    source_inertial: dict,
    part_translation: tuple[float, float, float],
) -> tuple[int, list[dict], bool]:
    tree = ET.parse(candidate_mjcf)
    root = tree.getroot()
    bodies = [body for body in root.iter("body") if body.get("name") == body_name]
    if len(bodies) != 1:
        raise ValueError(
            f"expected exactly one body named {body_name!r}, found {len(bodies)}"
        )
    body = bodies[0]
    inertia_frozen = freeze_inertia(body, source_inertial)
    old_geoms = collision_geoms(body, collision_group)
    if not old_geoms:
        raise ValueError(
            f"body {body_name!r} has no enabled collision geoms in group "
            f"{collision_group}"
        )
    physical_attributes = shared_physical_attributes(old_geoms, collision_group)
    insertion_index = min(list(body).index(geom) for geom in old_geoms)
    for geom in old_geoms:
        body.remove(geom)

    asset_element = root.find("asset")
    if asset_element is None:
        asset_element = ET.Element("asset")
        root.insert(0, asset_element)
    existing_mesh_names = {
        mesh.get("name") for mesh in asset_element.findall("mesh") if mesh.get("name")
    }

    asset_key = safe_name(record["asset"])
    source_dir = coacd_root / "assets" / record["asset"]
    collision_dir = candidate_mjcf.parent / "coacd_collision" / asset_key
    collision_dir.mkdir(parents=True)
    copied_parts = []
    for index, part in enumerate(record["parts"]):
        source = source_dir / part["file"]
        destination = collision_dir / part["file"]
        shutil.copy2(source, destination)
        copied_hash = sha256_file(destination)
        if copied_hash != part["sha256"]:
            raise RuntimeError(f"copied part hash mismatch: {destination}")

        mesh_name = f"coacd_{asset_key}_{index:03d}"
        if mesh_name in existing_mesh_names:
            raise ValueError(f"MJCF mesh name already exists: {mesh_name}")
        existing_mesh_names.add(mesh_name)
        relative_path = destination.relative_to(candidate_mjcf.parent).as_posix()
        ET.SubElement(
            asset_element,
            "mesh",
            {"name": mesh_name, "file": relative_path},
        )
        geom_attributes = {
            "name": f"{mesh_name}_collision",
            "type": "mesh",
            "mesh": mesh_name,
            **physical_attributes,
        }
        if any(part_translation):
            geom_attributes["pos"] = format_vector(part_translation)
        body.insert(insertion_index + index, ET.Element("geom", geom_attributes))
        copied_parts.append(
            {
                "file": relative_path,
                "sha256": copied_hash,
                "mesh": mesh_name,
            }
        )

    ET.indent(tree, space="  ")
    tree.write(candidate_mjcf, encoding="utf-8", xml_declaration=True)
    return len(old_geoms), copied_parts, inertia_frozen


def apply_coacd_to_model_xml(
    source_model: mujoco.MjModel,
    source_xml: str,
    coacd_output: str | Path,
    body_names: list[str] | tuple[str, ...],
    *,
    collision_group: int = 0,
    asset_name: str | None = None,
    source_base_dir: str | Path | None = None,
    part_translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[mujoco.MjModel, str, dict]:
    """Return a new model/XML with selected bodies using recorded CoACD parts."""
    if collision_group < 0 or collision_group > 5:
        raise ValueError("collision_group must be in [0, 5]")
    selected_bodies = tuple(dict.fromkeys(body_names))
    if not selected_bodies:
        raise ValueError("at least one body name is required")
    translation = validate_translation(part_translation)

    coacd_root = Path(coacd_output).expanduser().resolve()
    record, index_path = load_coacd_asset(coacd_root, asset_name)
    root = ET.fromstring(source_xml)
    asset_element = root.find("asset")
    if asset_element is None:
        asset_element = ET.Element("asset")
        root.insert(0, asset_element)
    base_dir = (
        Path(source_base_dir).expanduser().resolve()
        if source_base_dir is not None
        else None
    )
    for element in asset_element.iter():
        filename = element.get("file")
        if not filename or Path(filename).is_absolute():
            continue
        if base_dir is None:
            raise ValueError(
                f"source XML contains relative asset path {filename!r}; "
                "provide source_base_dir"
            )
        element.set("file", str((base_dir / filename).resolve()))
    existing_mesh_names = {
        mesh.get("name") for mesh in asset_element.findall("mesh") if mesh.get("name")
    }

    asset_key = safe_name(record["asset"])
    part_meshes = []
    part_root = coacd_root / "assets" / record["asset"]
    for index, part in enumerate(record["parts"]):
        mesh_name = f"coacd_runtime_{asset_key}_{index:03d}"
        if mesh_name in existing_mesh_names:
            raise ValueError(f"MJCF mesh name already exists: {mesh_name}")
        existing_mesh_names.add(mesh_name)
        part_path = (part_root / part["file"]).resolve()
        ET.SubElement(
            asset_element,
            "mesh",
            {"name": mesh_name, "file": str(part_path)},
        )
        part_meshes.append(mesh_name)

    removed_total = 0
    added_total = 0
    source_inertials = {}
    for body_name in selected_bodies:
        matches = [body for body in root.iter("body") if body.get("name") == body_name]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one body named {body_name!r}, found {len(matches)}"
            )
        body = matches[0]
        old_geoms = collision_geoms(body, collision_group)
        if not old_geoms:
            raise ValueError(
                f"body {body_name!r} has no enabled collision geoms in group "
                f"{collision_group}"
            )
        physical_attributes = shared_physical_attributes(old_geoms, collision_group)
        source_inertial = body_inertial_record(source_model, body_name)
        freeze_inertia(body, source_inertial)
        source_inertials[body_name] = source_inertial

        insertion_index = min(list(body).index(geom) for geom in old_geoms)
        for geom in old_geoms:
            body.remove(geom)
        body_key = safe_name(body_name)
        for index, mesh_name in enumerate(part_meshes):
            attributes = {
                "name": f"{body_key}_coacd_collision_{index:03d}",
                "type": "mesh",
                "mesh": mesh_name,
                **physical_attributes,
            }
            if any(translation):
                attributes["pos"] = format_vector(translation)
            body.insert(insertion_index + index, ET.Element("geom", attributes))
        removed_total += len(old_geoms)
        added_total += len(part_meshes)

    candidate_xml = ET.tostring(root, encoding="unicode")
    candidate_model = mujoco.MjModel.from_xml_string(candidate_xml)
    inertia_delta = 0.0
    for body_name, source_inertial in source_inertials.items():
        candidate_inertial = body_inertial_record(candidate_model, body_name)
        inertia_delta = max(
            inertia_delta,
            inertial_max_delta(source_inertial, candidate_inertial),
        )
    if inertia_delta > 1e-12:
        raise RuntimeError(
            f"runtime candidate body inertia changed (max delta={inertia_delta:.3e})"
        )
    if (candidate_model.nq, candidate_model.nv, candidate_model.nu) != (
        source_model.nq,
        source_model.nv,
        source_model.nu,
    ):
        raise RuntimeError("runtime candidate changed state or control dimensions")

    source_collision = int(
        ((source_model.geom_contype != 0) | (source_model.geom_conaffinity != 0)).sum()
    )
    candidate_collision = int(
        (
            (candidate_model.geom_contype != 0)
            | (candidate_model.geom_conaffinity != 0)
        ).sum()
    )
    stats = {
        "coacd_asset": record["asset"],
        "coacd_index_sha256": sha256_file(index_path),
        "body_names": list(selected_bodies),
        "part_count": len(part_meshes),
        "removed_collision_geoms": removed_total,
        "added_collision_mesh_geoms": added_total,
        "collision_geoms_before": source_collision,
        "collision_geoms_after": candidate_collision,
        "body_inertial_max_delta": inertia_delta,
        "part_translation": list(translation),
    }
    return candidate_model, candidate_xml, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy an MJCF asset directory and replace one body's collision geoms "
            "with verified CoACD parts. Source files are never modified."
        )
    )
    parser.add_argument("--mjcf", required=True)
    parser.add_argument("--coacd-output", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--asset")
    parser.add_argument("--body", required=True)
    parser.add_argument("--collision-group", type=int, default=0)
    parser.add_argument("--translation", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_mjcf = Path(args.mjcf).expanduser().resolve()
    coacd_root = Path(args.coacd_output).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if not source_mjcf.is_file():
        raise FileNotFoundError(source_mjcf)
    if args.collision_group < 0 or args.collision_group > 5:
        raise ValueError("--collision-group must be in [0, 5]")
    part_translation = validate_translation(args.translation)
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    if source_mjcf.parent == output_root or source_mjcf.parent in output_root.parents:
        raise ValueError("--output-root must not be inside the source asset directory")

    record, index_path = load_coacd_asset(coacd_root, args.asset)
    source_model = mujoco.MjModel.from_xml_path(str(source_mjcf))
    source_inertial = body_inertial_record(source_model, args.body)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent)
    )
    try:
        shutil.copytree(source_mjcf.parent, temporary_root, dirs_exist_ok=True)
        candidate_mjcf = temporary_root / source_mjcf.name
        removed, copied_parts, inertia_frozen = rewrite_candidate(
            candidate_mjcf,
            coacd_root,
            record,
            args.body,
            args.collision_group,
            source_inertial,
            part_translation,
        )
        candidate_model = mujoco.MjModel.from_xml_path(str(candidate_mjcf))
        candidate_inertial = body_inertial_record(candidate_model, args.body)
        inertia_delta = inertial_max_delta(source_inertial, candidate_inertial)
        if inertia_delta > 1e-12:
            raise RuntimeError(
                f"candidate body inertia changed (max delta={inertia_delta:.3e})"
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tool": "mjcf_coacd_candidate.py",
            "source_mjcf": str(source_mjcf),
            "source_mjcf_sha256": sha256_file(source_mjcf),
            "coacd_index": str(index_path),
            "coacd_index_sha256": sha256_file(index_path),
            "coacd_asset": record["asset"],
            "body": args.body,
            "collision_group": args.collision_group,
            "part_translation": list(part_translation),
            "source_body_inertial": source_inertial,
            "candidate_body_inertial": candidate_inertial,
            "body_inertial_max_delta": inertia_delta,
            "compiled_inertia_frozen": inertia_frozen,
            "removed_collision_geoms": removed,
            "added_collision_mesh_geoms": len(copied_parts),
            "candidate_mjcf": source_mjcf.name,
            "candidate_mjcf_sha256": sha256_file(candidate_mjcf),
            "parts": copied_parts,
        }
        write_json_atomic(temporary_root / "candidate_manifest.json", manifest)
        os.replace(temporary_root, output_root)
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise

    print(f"wrote {output_root}")
    print(
        f"candidate={output_root / source_mjcf.name} "
        f"removed={removed} added={len(copied_parts)}"
    )


if __name__ == "__main__":
    main()
