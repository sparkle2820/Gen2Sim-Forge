#!/usr/bin/env python3
"""Bounded, CPU-only intake audit for one DuoBench object and task structure.

This module intentionally does not register assets and does not run CoACD,
rendering, GPU code, or simulation rollouts.  It records absence, execution
errors, and explicit refusals as different outcomes so silence cannot become a
PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


PASS = "PASS"
FAIL = "FAIL"
INCOMPLETE = "INCOMPLETE"
ERROR = "ERROR"
SKIPPED = "SKIPPED"
STATUSES = (PASS, FAIL, INCOMPLETE, ERROR, SKIPPED)

DUOBENCH_REPO = "RobotControlStack/duobench"
DUOBENCH_COMMIT = "0b3cebd23b04d13fdf00318245648e859b184272"

LICENSE_PATHS = (
    "LICENSE",
    "THIRD_PARTY_LICENSES.md",
    "assets/robots/fr3/LICENSE",
    "assets/grippers/franka_hand/LICENSE",
)
LICENSE_CHECKS = tuple(f"license:{path}" for path in LICENSE_PATHS)
OBJECT_XML_REL = "assets/objects/bin_sort/black_tri_cylinder.xml"
OBJECT_MESH_REL = "assets/objects/bin_sort/assets/tri_cylinder.obj"
OBJECT_GATE_CHECKS = tuple(f"gate:{name}" for name in (
    "watertight", "scale", "frame", "coacd", "collision", "mass", "friction", "render",
))
OBJECT_REQUIRED_CHECKS = (
    "input:object_xml",
    "input:object_mesh",
    "object:compile",
    "object:mesh_load",
    *OBJECT_GATE_CHECKS,
    "gate:collision_dynamic",
    "gate:friction_dynamic",
    "contract:source_ref",
    "contract:units_frame",
    "contract:collision_provenance",
    "contract:physics_provenance",
    "contract:render_availability",
    "contract:libero_interface",
    "contract:assert_ingested",
)
TASK_SOURCE_RELS = (
    "assets/robots/fr3/fr3_complete.xml",
    "assets/robots/fr3/fr3_common.xml",
    "assets/robots/fr3/fr3.xml",
    "assets/grippers/franka_hand/franka_hand.xml",
    "assets/scenes/vention_table/vention_world.xml",
    "assets/scenes/vention_table/vention_table.xml",
    "assets/objects/carry_pot/pot.xml",
    "assets/objects/carry_pot/stove.xml",
    "src/duobench/tasks/carry_pot.py",
    "src/duobench/utils/vention_config.py",
)
TASK_REQUIRED_CHECKS = (
    *(f"input:{path}" for path in TASK_SOURCE_RELS),
    "task:source_semantics",
    "task:compile",
    "task:dual_arm_structure",
    "task:canonical_xml",
    "task:geometry_payload",
    "task:robot_ingest_contract",
    "task:object_gate_scope",
)

# Git blob identities from the official repository at DUOBENCH_COMMIT.  This is
# deliberately a small, closed allow-list; robot/table geometry is not fetched.
MINIMAL_BLOBS: dict[str, tuple[str, int]] = {
    "LICENSE": ("a0383458deebc45a770400c464dae6582f003b2c", 10254),
    "README.md": ("361b5a53bb2295ac1e66631142680f5fe15d260f", 12613),
    "THIRD_PARTY_LICENSES.md": ("818ac370ac3682c2d80dc20e957f0c2974de6140", 5412),
    "assets/grippers/franka_hand/LICENSE": (
        "0d423258c8bade8256b9308e07c23eed64fcb2e5", 189,
    ),
    "assets/grippers/franka_hand/franka_hand.xml": (
        "dc43fb30ace99132fb9e587b788edde795063ec6", 5515,
    ),
    "assets/objects/bin_sort/assets/tri_cylinder.obj": (
        "7eba2db2f165e798b32c67ecb1567230662c6c13", 569,
    ),
    "assets/objects/bin_sort/black_tri_cylinder.xml": (
        "345a5f38211305d74f806bd1a9dcceb349625796", 1008,
    ),
    "assets/objects/carry_pot/pot.xml": (
        "668c4680930e668da3aa78ec360e0ce01a5064bb", 2721,
    ),
    "assets/objects/carry_pot/stove.xml": (
        "87cbb8ffcd6d9631f304b70b33668346fa63af7b", 1276,
    ),
    "assets/robots/fr3/LICENSE": (
        "2c6504223c0dcb5fd195c09fb5f1ea50b3d6da30", 188,
    ),
    "assets/robots/fr3/fr3.xml": (
        "f61895fe3cf3380a6cd80fb6c34c5865beb1c402", 8602,
    ),
    "assets/robots/fr3/fr3_common.xml": (
        "a8e84d43a413fb67613253d3e9d460008b00c241", 3592,
    ),
    "assets/robots/fr3/fr3_complete.xml": (
        "338d52b61dff55b0d4a1542fa25e61762033a335", 98,
    ),
    "assets/scenes/vention_table/vention_table.xml": (
        "466fd4891d45fcfe0f9c6bcf30b5af81327d7df2", 2727,
    ),
    "assets/scenes/vention_table/vention_world.xml": (
        "742467681b52c77d047654cde377e5a0ff665fad", 1065,
    ),
    "src/duobench/tasks/carry_pot.py": (
        "01cb49529393dd2e20d503456d8e7395f7a785a8", 10232,
    ),
    "src/duobench/utils/vention_config.py": (
        "cc729cbea8bb4da0c3c9fba8c33abcce0dcdff15", 1541,
    ),
}


@dataclass(frozen=True)
class AuditRecord:
    """One observable audit outcome; JSON-ready via :meth:`to_dict`."""

    check: str
    status: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown audit status {self.status!r}")
        if not self.check:
            raise ValueError("audit check must be named")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_records(records: Iterable[AuditRecord],
                      required: Iterable[str] = ()) -> dict[str, Any]:
    """Summarize records while requiring positive evidence for every check.

    ERROR, INCOMPLETE and FAIL remain separate counts.  Overall precedence is
    ERROR -> INCOMPLETE -> FAIL -> PASS, but the component counts preserve an
    explicit refusal even when another component never ran.
    """

    by_name = {record.check: record for record in records}
    missing = [name for name in required if name not in by_name]
    effective = list(by_name.values()) + [
        AuditRecord(name, INCOMPLETE, "required check produced no record")
        for name in missing
    ]
    counts = {status: 0 for status in STATUSES}
    for record in effective:
        counts[record.status] += 1
    if counts[ERROR]:
        status = ERROR
    elif counts[INCOMPLETE]:
        status = INCOMPLETE
    elif counts[FAIL]:
        status = FAIL
    elif effective and counts[PASS] == len(effective):
        status = PASS
    else:
        status = INCOMPLETE
    return {
        "status": status,
        "counts": counts,
        "missing_records": missing,
        "records": [record.to_dict() for record in effective],
    }


def _license_record(path: str, value: object) -> AuditRecord:
    name = f"license:{path}"
    if value is None:
        return AuditRecord(name, INCOMPLETE, f"{path} is absent")
    if isinstance(value, BaseException):
        return AuditRecord(
            name, ERROR, f"{type(value).__name__}: {value}",
            {"path": path},
        )
    try:
        text = bytes(value).decode("utf-8")
    except Exception as exc:  # noqa: BLE001 - classification boundary
        return AuditRecord(name, ERROR, f"{type(exc).__name__}: {exc}", {"path": path})

    if path == "LICENSE":
        markers = ("Apache License", "Version 2.0")
    elif path == "THIRD_PARTY_LICENSES.md":
        markers = (
            "assets/robots/fr3",
            "MuJoCo Menagerie Franka FR3",
            "assets/grippers/franka_hand",
            "All other contents",
            "Apache-2.0",
        )
    else:
        markers = ("MuJoCo", "License: Apache-2.0", "THIRD_PARTY_LICENSES.md")
    absent = [marker for marker in markers if marker not in text]
    if absent:
        return AuditRecord(
            name, FAIL, f"required licence scope markers absent: {absent}",
            {"path": path, "required_markers": list(markers)},
        )
    return AuditRecord(
        name, PASS, f"{path} present and expected scope markers found",
        {"path": path, "required_markers": list(markers)},
    )


def audit_license_lineage(files: Mapping[str, object]
                          ) -> tuple[list[AuditRecord], dict[str, Optional[dict]]]:
    """Audit the four licence files and return the explicit lineage split."""

    records = [_license_record(path, files.get(path)) for path in LICENSE_PATHS]
    all_pass = all(record.status == PASS for record in records)
    if not all_pass:
        return records, {"object": None, "robot": None, "gripper": None}
    manifest: dict[str, Optional[dict]] = {
        "object": {
            "path_scope": "assets/objects/bin_sort/**",
            "license": "Apache-2.0",
            "upstream_lineage": ["DuoBench"],
            "redistributable": True,
        },
        "robot": {
            "path_scope": "assets/robots/fr3/**",
            "license": "Apache-2.0 + bundled BSD notice",
            "upstream_lineage": ["MuJoCo Menagerie", "DuoBench"],
            "redistributable": True,
        },
        "gripper": {
            "path_scope": "assets/grippers/franka_hand/**",
            "license": "Apache-2.0 + bundled BSD notice",
            "upstream_lineage": ["MuJoCo Menagerie", "DuoBench"],
            "redistributable": True,
        },
    }
    return records, manifest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_upstream_path(path: str, path_maps: Mapping[str, str]) -> Path:
    for upstream, local in sorted(path_maps.items(), key=lambda item: -len(item[0])):
        if path == upstream or path.startswith(upstream.rstrip("/") + "/"):
            suffix = path[len(upstream):].lstrip("/")
            return Path(local) / suffix
    return Path(path)


def audit_exact_hash(candidate_path: Path | str,
                     registry: Mapping[str, Mapping[str, Any]],
                     path_maps: Mapping[str, str] | None = None) -> AuditRecord:
    """Classify one mesh using byte SHA-256 only.

    A registry entry is covered when it carries ``visual_mesh_sha256`` or its
    recorded upstream mesh is locally readable (after an optional prefix map).
    Any uncovered entry prevents an ``EXACT_NEW`` verdict.  Descriptor and
    tolerance fields are intentionally ignored.
    """

    candidate = Path(candidate_path)
    try:
        candidate_hash = _sha256_file(candidate)
    except Exception as exc:  # noqa: BLE001 - audit status boundary
        return AuditRecord(
            "dedup:exact_hash", ERROR,
            f"candidate hash failed: {type(exc).__name__}: {exc}",
            {"candidate_path": str(candidate), "method": "sha256-bytes"},
        )

    mappings = path_maps or {}
    matches: list[str] = []
    uncovered: list[str] = []
    covered_entries: list[dict[str, str]] = []
    covered = 0
    for key, entry in registry.items():
        digest = entry.get("visual_mesh_sha256")
        if not (isinstance(digest, str) and len(digest) == 64):
            upstream = entry.get("mesh_path_upstream")
            if isinstance(upstream, str):
                resolved = _map_upstream_path(upstream, mappings)
                try:
                    digest = _sha256_file(resolved)
                except Exception:  # Missing evidence remains INCOMPLETE below.
                    digest = None
            else:
                digest = None
        if digest is None:
            uncovered.append(str(key))
            continue
        digest = digest.lower()
        covered += 1
        covered_entries.append({"key": str(key), "visual_mesh_sha256": digest})
        if digest == candidate_hash:
            matches.append(str(key))

    covered_entries.sort(key=lambda item: (item["key"], item["visual_mesh_sha256"]))
    covered_manifest = json.dumps(
        covered_entries, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")

    evidence = {
        "method": "sha256-bytes",
        "candidate_path": str(candidate),
        "candidate_sha256": candidate_hash,
        "coverage": {"covered": covered, "total": len(registry)},
        # Keep the exact comparison set self-contained. A bare "127/127"
        # cannot be reproduced after the input registry disappears.
        "covered_registry_entries": covered_entries,
        "covered_registry_manifest_sha256": hashlib.sha256(
            covered_manifest,
        ).hexdigest(),
        "matches": sorted(matches),
        "uncovered": sorted(uncovered),
    }
    if matches:
        return AuditRecord(
            "dedup:exact_hash", SKIPPED,
            "EXACT_DUPLICATE",
            evidence,
        )
    if uncovered:
        return AuditRecord(
            "dedup:exact_hash", INCOMPLETE,
            "exact-hash registry coverage is incomplete; cannot assert new",
            evidence,
        )
    return AuditRecord("dedup:exact_hash", PASS, "EXACT_NEW", evidence)


def _git_blob_sha1(payload: bytes) -> str:
    header = b"blob " + str(len(payload)).encode("ascii") + b"\0"
    return hashlib.sha1(header + payload).hexdigest()  # noqa: S324


def _fetch_url(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "duobench-intake/1"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        return response.read()


def fetch_minimal_source(destination: Path | str,
                         fetcher=None,
                         blobs: Mapping[str, tuple[str, int]] | None = None,
                         ) -> list[AuditRecord]:
    """Fetch the closed source allow-list and publish it transactionally."""

    destination = Path(destination)
    selected = dict(MINIMAL_BLOBS if blobs is None else blobs)
    fetch = _fetch_url if fetcher is None else fetcher
    if destination.exists():
        return [AuditRecord(
            "fetch:destination", ERROR,
            f"refusing to overwrite existing destination {destination}",
            {"destination": str(destination)},
        )]

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".duobench-stage-", dir=destination.parent))
    records: list[AuditRecord] = []
    try:
        for path, (expected_sha1, expected_size) in selected.items():
            url = (
                f"https://raw.githubusercontent.com/{DUOBENCH_REPO}/"
                f"{DUOBENCH_COMMIT}/{path}"
            )
            try:
                payload = bytes(fetch(url))
                actual_sha1 = _git_blob_sha1(payload)
                actual_size = len(payload)
                if actual_sha1 != expected_sha1 or actual_size != expected_size:
                    raise ValueError(
                        "Git blob verification mismatch: "
                        f"sha1 {actual_sha1} != {expected_sha1} or "
                        f"size {actual_size} != {expected_size}"
                    )
                target = staging / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                records.append(AuditRecord(
                    f"fetch:{path}", PASS, "commit-pinned Git blob verified",
                    {
                        "url": url,
                        "git_blob_sha1": actual_sha1,
                        "size": actual_size,
                    },
                ))
            except Exception as exc:  # noqa: BLE001 - audit status boundary
                records.append(AuditRecord(
                    f"fetch:{path}", ERROR,
                    f"{type(exc).__name__}: {exc}",
                    {
                        "url": url,
                        "expected_git_blob_sha1": expected_sha1,
                        "expected_size": expected_size,
                    },
                ))
        if records and all(record.status == PASS for record in records):
            os.replace(staging, destination)
        else:
            shutil.rmtree(staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return records


def _gate_record(result) -> AuditRecord:
    return AuditRecord(
        f"gate:{result.gate}", PASS if result.passed else FAIL,
        result.detail,
        {"measured": result.measured, "threshold": result.threshold},
    )


def _finish_object(records: list[AuditRecord], measurements: dict[str, Any]) -> dict[str, Any]:
    return {
        "selection": {
            "name": "black_tri_cylinder",
            "xml": OBJECT_XML_REL,
            "visual_mesh": OBJECT_MESH_REL,
            "lineage": ["DuoBench"],
            "kind": "rigid_object",
        },
        "measurements": measurements,
        "summary": summarize_records(records, required=OBJECT_REQUIRED_CHECKS),
        "records": [record.to_dict() for record in records],
    }


def _append_not_run(records: list[AuditRecord], checks: Iterable[str], reason: str) -> None:
    existing = {record.check for record in records}
    records.extend(
        AuditRecord(check, INCOMPLETE, reason)
        for check in checks
        if check not in existing
    )


def audit_duobench_object(source_root: Path | str) -> dict[str, Any]:
    """Audit DuoBench's original triangular-prism object without admitting it.

    The source XML asks MuJoCo to use the visual mesh as one implicit convex
    collision hull.  The watertight gate therefore receives an ephemeral CPU
    reconstruction of that hull, while the original mesh closure is retained
    as a measurement.  No decomposition or dynamics are run.
    """

    source_root = Path(source_root)
    xml_path = source_root / OBJECT_XML_REL
    mesh_path = source_root / OBJECT_MESH_REL
    records: list[AuditRecord] = []
    measurements: dict[str, Any] = {
        "collision_method": "mujoco_convex_hull_of_visual",
        "collision_representation": "cpu_reconstruction_of_mujoco_implicit_convex_hull",
    }
    for check, path in (
        ("input:object_xml", xml_path),
        ("input:object_mesh", mesh_path),
    ):
        if path.is_file():
            records.append(AuditRecord(check, PASS, "required source file present", {
                "path": str(path), "sha256": _sha256_file(path),
            }))
        else:
            records.append(AuditRecord(check, INCOMPLETE, "required source file absent", {
                "path": str(path),
            }))
    if any(record.status != PASS for record in records):
        _append_not_run(
            records,
            OBJECT_REQUIRED_CHECKS,
            "not run because an object source input is absent",
        )
        return _finish_object(records, measurements)

    try:
        import mujoco
        import numpy as np
        import trimesh
        from asset_gates import (
            check_collision,
            check_frame,
            check_friction,
            check_mass,
            check_scale,
            check_watertight,
            invariant_scale,
        )
        from asset_registry import collision_hash, geometry_hash
        from ingest_contracts import (
            CollisionProvenance,
            LiberoInterfaceBinding,
            UnitsFrame,
        )

        model = mujoco.MjModel.from_xml_path(str(xml_path))
        records.append(AuditRecord("object:compile", PASS, "MuJoCo CPU compile succeeded", {
            "mujoco_version": mujoco.__version__,
            "nbody": int(model.nbody),
            "njnt": int(model.njnt),
            "ngeom": int(model.ngeom),
            "nmesh": int(model.nmesh),
        }))
    except Exception as exc:  # noqa: BLE001 - crash must remain ERROR
        records.append(AuditRecord(
            "object:compile", ERROR,
            f"{type(exc).__name__}: {exc}",
            {"xml": str(xml_path)},
        ))
        _append_not_run(
            records,
            OBJECT_REQUIRED_CHECKS,
            "not run because object compilation crashed",
        )
        return _finish_object(records, measurements)

    try:
        mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"expected Trimesh, got {type(mesh).__name__}")
        records.append(AuditRecord("object:mesh_load", PASS, "source mesh parsed on CPU", {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
        }))
    except Exception as exc:  # noqa: BLE001 - crash must remain ERROR
        records.append(AuditRecord(
            "object:mesh_load", ERROR,
            f"{type(exc).__name__}: {exc}",
            {"mesh": str(mesh_path)},
        ))
        _append_not_run(
            records,
            OBJECT_REQUIRED_CHECKS,
            "not run because source mesh parsing crashed",
        )
        return _finish_object(records, measurements)

    source_extents = np.asarray(mesh.extents, dtype=float)
    hull = mesh.convex_hull
    hull_volume = float(abs(hull.volume))
    measurements.update({
        "source_mesh_sha256": _sha256_file(mesh_path),
        "source_mesh_watertight": bool(mesh.is_watertight),
        "source_mesh_convex": bool(mesh.is_convex),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "extents_m": source_extents.tolist(),
        "implicit_hull_volume_m3": hull_volume,
    })

    with tempfile.TemporaryDirectory(prefix="duobench-implicit-hull-") as tmp:
        hull_path = Path(tmp) / "implicit_hull.obj"
        hull.export(hull_path)
        records.append(_gate_record(check_watertight([str(hull_path)], str(mesh_path))))

        units = UnitsFrame(
            source_length_unit="m",
            source_up_axis="z",
            source_handedness="right",
            scale_to_meters=1.0,
            axis_permutation=(0, 1, 2),
            axis_sign=(1.0, 1.0, 1.0),
            origin_convention="mesh_origin",
        )
        records.append(AuditRecord(
            "contract:units_frame", PASS,
            "metres, right-handed, Z-up identity transform is explicit",
            asdict(units),
        ))

        mesh_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_MESH, "black_tri_cylinder",
        )
        if mesh_id < 0:
            raise RuntimeError("compiled mesh black_tri_cylinder is absent")
        vert_adr = int(model.mesh_vertadr[mesh_id])
        vert_num = int(model.mesh_vertnum[mesh_id])
        compiled_vertices = np.asarray(
            model.mesh_vert[vert_adr:vert_adr + vert_num], dtype=float,
        )
        compiled_extents = np.ptp(compiled_vertices, axis=0)
        records.append(_gate_record(check_scale(source_extents)))
        records.append(_gate_record(check_frame(
            units,
            source_extents,
            compiled_extents,
            source_signed_volume=float(mesh.volume),
            source_circumradius=invariant_scale(mesh.vertices),
            compiled_circumradius=invariant_scale(compiled_vertices),
        )))
        records.append(AuditRecord(
            "gate:coacd", INCOMPLETE,
            "not run: this bounded intake forbids CoACD",
            {"method": "not_run", "reason": "scope prohibition"},
        ))
        records.append(_gate_record(check_collision(model)))
        records.append(AuditRecord(
            "gate:collision_dynamic", INCOMPLETE,
            "settle/contact/penetration probes not run in the CPU intake",
            {"contacts_seen": None, "max_penetration_m": None},
        ))

        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "black_tri_cylinder_body",
        )
        collision_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "black_tri_cylinder_collision_geom",
        )
        if body_id < 0 or collision_geom_id < 0:
            raise RuntimeError("compiled object body or collision geom is absent")
        # The visual geom omits density, so MuJoCo contributes its 1000 kg/m^3
        # loader default in addition to the collision geom's explicit 20.
        declared_mass = hull_volume * (1000.0 + 20.0)
        compiled_mass = float(model.body_mass[body_id])
        records.append(_gate_record(check_mass(
            compiled_mass,
            declared_mass,
            np.asarray(model.body_inertia[body_id], dtype=float),
            hull_volume,
        )))
        friction = np.asarray(model.geom_friction[collision_geom_id], dtype=float)
        records.append(_gate_record(check_friction(
            friction, "upstream_declared",
        )))
        records.append(AuditRecord(
            "gate:friction_dynamic", INCOMPLETE,
            "incline/static-drift probes not run in the CPU intake",
            {"slide_below": None, "slide_above": None, "static_drift": None},
        ))
        records.append(AuditRecord(
            "gate:render", INCOMPLETE,
            "not run: active local render smoke forbids this intake from rendering",
            {"cpu_render": None, "mjwarp_render": None},
        ))

        geom_key = geometry_hash(str(mesh_path))
        collision_key = collision_hash([str(hull_path)])
        collision_contract = CollisionProvenance(
            method="mujoco_convex_hull_of_visual",
            collision_hash=collision_key,
            part_count=1,
            derived_from=geom_key,
        )
        records.append(AuditRecord(
            "contract:collision_provenance", PASS,
            "one implicit MuJoCo convex hull is declared without pretending it is CoACD",
            asdict(collision_contract),
        ))

    records.append(AuditRecord(
        "contract:source_ref", INCOMPLETE,
        "bounded Git-blob subset has no upstream archive bytes; SourceRef.archive_sha256 cannot be truthfully populated",
        {"commit": DUOBENCH_COMMIT, "individual_git_blobs_verified": True},
    ))
    records.append(AuditRecord(
        "contract:physics_provenance", INCOMPLETE,
        "mass combines an upstream density=20 collision geom with MuJoCo's implicit density=1000 visual geom; current single mass_source enum cannot encode both",
        {
            "compiled_mass_kg": compiled_mass,
            "effective_density_kg_m3": compiled_mass / hull_volume,
            "visual_density_source": "mujoco_loader_default",
            "collision_density_source": "upstream_declared",
        },
    ))
    records.append(AuditRecord(
        "contract:render_availability", INCOMPLETE,
        "render availability was not measured in this CPU-only intake",
    ))

    site_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)
        for site_id in range(model.nsite)
    }
    sites = {
        name: name in site_names
        for name in ("bottom_site", "top_site", "horizontal_radius_site")
    }
    visual_geom_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "black_tri_cylinder_visual_geom",
    )
    try:
        LiberoInterfaceBinding(
            mjcf_path_rel=OBJECT_XML_REL,
            mjcf_sha256=_sha256_file(xml_path),
            body_name="black_tri_cylinder_body",
            sites_present=sites,
            joint_type="free",
            robosuite_object_class="MujocoXMLObject",
            visual_geom_group=int(model.geom_group[visual_geom_id]),
            collision_geom_group=int(model.geom_group[collision_geom_id]),
            bddl_object_category=None,
            success_predicate_ready=False,
        )
    except ValueError as exc:
        records.append(AuditRecord(
            "contract:libero_interface", FAIL, str(exc),
            {"sites_present": sites},
        ))
    else:
        records.append(AuditRecord(
            "contract:libero_interface", PASS,
            "LIBERO object interface binding constructed",
            {"sites_present": sites},
        ))
    records.append(AuditRecord(
        "contract:assert_ingested", INCOMPLETE,
        "IngestedAsset cannot be constructed: SourceRef, physics provenance, render evidence and all eight PASS gates are absent",
    ))

    measurements.update({
        "compiled_mass_kg": compiled_mass,
        "effective_density_kg_m3": compiled_mass / hull_volume,
        "compiled_friction": friction.tolist(),
        "geometry_hash": geom_key,
        "collision_hash": collision_key,
        "sites_present": sites,
    })
    return _finish_object(records, measurements)


_PLACEHOLDER_OBJ = """\
v 0 0 0
v 0.01 0 0
v 0 0.01 0
v 0 0 0.01
f 1 3 2
f 1 2 4
f 2 3 4
f 3 1 4
"""
def _placeholder_stl_bytes() -> bytes:
    vertices = (
        (0.0, 0.0, 0.0),
        (0.01, 0.0, 0.0),
        (0.0, 0.01, 0.0),
        (0.0, 0.0, 0.01),
    )
    faces = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
    payload = bytearray(b"DuoBench structural placeholder".ljust(80, b"\0"))
    payload.extend(struct.pack("<I", len(faces)))
    for face in faces:
        payload.extend(struct.pack("<3f", 0.0, 0.0, 0.0))
        for vertex in face:
            payload.extend(struct.pack("<3f", *vertices[vertex]))
        payload.extend(struct.pack("<H", 0))
    return bytes(payload)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def _placeholder_png_bytes() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    rgba_scanline = b"\x00\xff\xff\xff\xff"
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(rgba_scanline))
        + _png_chunk(b"IEND", b"")
    )


def _materialize_placeholder_assets(stage_root: Path) -> list[str]:
    """Create tiny compile-only payloads for mesh/texture references.

    The generated files are deliberately excluded from every geometry verdict.
    They prove XML topology and namespace compatibility, nothing about shape.
    """

    made: list[str] = []
    for rel in TASK_SOURCE_RELS:
        if not rel.endswith(".xml"):
            continue
        xml_path = stage_root / rel
        tree = ET.parse(xml_path)
        root = tree.getroot()
        compiler = root.find("compiler")
        meshdir = ""
        texturedir = ""
        if compiler is not None:
            meshdir = compiler.get("meshdir") or compiler.get("assetdir") or ""
            texturedir = compiler.get("texturedir") or compiler.get("assetdir") or ""
        for element in root.findall(".//mesh"):
            filename = element.get("file")
            if not filename:
                continue
            target = xml_path.parent / meshdir / filename
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            suffix = target.suffix.lower()
            if suffix == ".obj":
                target.write_text(_PLACEHOLDER_OBJ)
            elif suffix == ".stl":
                target.write_bytes(_placeholder_stl_bytes())
            else:
                raise ValueError(f"unsupported placeholder mesh format {suffix}: {target}")
            made.append(str(target.relative_to(stage_root)))
        for element in root.findall(".//texture"):
            filename = element.get("file")
            if not filename:
                continue
            target = xml_path.parent / texturedir / filename
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix.lower() != ".png":
                raise ValueError(f"unsupported placeholder texture format: {target}")
            target.write_bytes(_placeholder_png_bytes())
            made.append(str(target.relative_to(stage_root)))
    return sorted(made)


def _finish_task(records: list[AuditRecord], measurements: dict[str, Any]) -> dict[str, Any]:
    return {
        "selection": {
            "task": "carry_pot",
            "instruction": "use two arms to carry the pot at the handle on the stove",
            "scene": "VentionSceneFR3Duo",
            "robot_combo": "2 x (FR3 + Franka hand)",
            "composition": "official Python ModelComposer; no canonical static task XML",
        },
        "measurements": measurements,
        "summary": summarize_records(records, required=TASK_REQUIRED_CHECKS),
        "records": [record.to_dict() for record in records],
    }


def _model_names(model, mujoco, obj_type, count: int) -> list[str]:
    return [
        mujoco.mj_id2name(model, obj_type, index) or ""
        for index in range(count)
    ]


def audit_dual_arm_structure(source_root: Path | str) -> dict[str, Any]:
    """Compile a structure-only carry_pot composite on CPU.

    Official XML and Python task declarations are used, but omitted large
    geometry is replaced in a temporary tree.  No step, render, GPU work, or
    object gate is performed on FR3/hand components.
    """

    source_root = Path(source_root)
    records: list[AuditRecord] = []
    measurements: dict[str, Any] = {
        "compile_only": True,
        "simulation_steps": 0,
        "render_calls": 0,
        "object_gate_calls_on_robot_or_gripper": 0,
    }
    for rel in TASK_SOURCE_RELS:
        path = source_root / rel
        records.append(AuditRecord(
            f"input:{rel}",
            PASS if path.is_file() else INCOMPLETE,
            "required source file present" if path.is_file() else "required source file absent",
            {"path": str(path)},
        ))
    if any(record.status != PASS for record in records):
        _append_not_run(
            records,
            TASK_REQUIRED_CHECKS,
            "not run because a task/robot XML source input is absent",
        )
        return _finish_task(records, measurements)

    task_text = (source_root / "src/duobench/tasks/carry_pot.py").read_text()
    scene_text = (source_root / "src/duobench/utils/vention_config.py").read_text()
    markers = {
        "instruction": "use two arms to carry the pot at the handle on the stove" in task_text,
        "task_id": "carry_pot" in task_text,
        "duo_scene": "VentionSceneFR3Duo" in task_text,
        "duo_base": "EmptyWorldFR3Duo" in scene_text,
        "python_composer": "add_object_world_frame" in task_text,
    }
    if all(markers.values()):
        records.append(AuditRecord(
            "task:source_semantics", PASS,
            "official task source names the duo scene, carry_pot instruction and Python composition",
            markers,
        ))
    else:
        records.append(AuditRecord(
            "task:source_semantics", FAIL,
            "official task-source structural markers are missing",
            markers,
        ))

    try:
        import mujoco

        with tempfile.TemporaryDirectory(prefix="duobench-structure-") as tmp:
            stage_root = Path(tmp) / "source"
            for rel in TASK_SOURCE_RELS:
                source = source_root / rel
                target = stage_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            placeholders = _materialize_placeholder_assets(stage_root)

            def load(rel: str):
                return mujoco.MjSpec.from_file(str(stage_root / rel))

            def robot_with_hand():
                robot = load("assets/robots/fr3/fr3_complete.xml")
                hand = load("assets/grippers/franka_hand/franka_hand.xml")
                site = robot.site("attachment_site")
                if site is None:
                    raise ValueError("FR3 attachment_site is absent")
                robot.attach(hand, prefix="gripper_", site=site)
                return robot

            world = load("assets/scenes/vention_table/vention_world.xml")
            left_mount = world.worldbody.add_frame(
                name="left_mount", pos=[0.0, -0.35, 0.85], quat=[1.0, 0.0, 0.0, 0.0],
            )
            right_mount = world.worldbody.add_frame(
                name="right_mount", pos=[0.0, 0.35, 0.85], quat=[1.0, 0.0, 0.0, 0.0],
            )
            world.attach(robot_with_hand(), prefix="left_", frame=left_mount)
            world.attach(robot_with_hand(), prefix="right_", frame=right_mount)

            pot_frame = world.worldbody.add_frame(
                name="pot_mount", pos=[0.5, -0.1, 0.85], quat=[1.0, 0.0, 0.0, 0.0],
            )
            stove_frame = world.worldbody.add_frame(
                name="stove_mount", pos=[0.5, 0.3, 0.85], quat=[1.0, 0.0, 0.0, 0.0],
            )
            world.attach(
                load("assets/objects/carry_pot/pot.xml"),
                prefix="CarryPotTask_", frame=pot_frame,
            )
            world.attach(
                load("assets/objects/carry_pot/stove.xml"),
                prefix="CarryPotTask_", frame=stove_frame,
            )
            model = world.compile()

        records.append(AuditRecord(
            "task:compile", PASS,
            "derived dual-arm composite compiled on MuJoCo CPU without stepping",
            {
                "mujoco_version": mujoco.__version__,
                "placeholder_asset_count": len(placeholders),
            },
        ))
    except Exception as exc:  # noqa: BLE001 - crash must remain ERROR
        records.append(AuditRecord(
            "task:compile", ERROR,
            f"{type(exc).__name__}: {exc}",
        ))
        _append_not_run(
            records,
            TASK_REQUIRED_CHECKS,
            "not run because structure compilation crashed",
        )
        return _finish_task(records, measurements)

    joint_names = _model_names(model, mujoco, mujoco.mjtObj.mjOBJ_JOINT, model.njnt)
    actuator_names = _model_names(
        model, mujoco, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu,
    )
    body_names = set(_model_names(model, mujoco, mujoco.mjtObj.mjOBJ_BODY, model.nbody))
    site_names = set(_model_names(model, mujoco, mujoco.mjtObj.mjOBJ_SITE, model.nsite))
    left_arm = [name for name in joint_names if name.startswith("left_") and "gripper_" not in name]
    right_arm = [name for name in joint_names if name.startswith("right_") and "gripper_" not in name]
    left_gripper = [name for name in joint_names if name.startswith("left_gripper_")]
    right_gripper = [name for name in joint_names if name.startswith("right_gripper_")]
    expected_bodies = {
        "left_base", "right_base", "left_gripper_hand", "right_gripper_hand",
        "CarryPotTask_pot_body", "CarryPotTask_stove_body",
    }
    expected_sites = {
        "left_attachment_site", "right_attachment_site", "CarryPotTask_stove_site",
    }
    structure = {
        "left_arm_joint_count": len(left_arm),
        "right_arm_joint_count": len(right_arm),
        "left_gripper_joint_count": len(left_gripper),
        "right_gripper_joint_count": len(right_gripper),
        "missing_bodies": sorted(expected_bodies - body_names),
        "missing_sites": sorted(expected_sites - site_names),
        "nu": int(model.nu),
    }
    structural_ok = (
        len(left_arm) == 7
        and len(right_arm) == 7
        and len(left_gripper) == 2
        and len(right_gripper) == 2
        and not structure["missing_bodies"]
        and not structure["missing_sites"]
        and model.nu == 16
    )
    records.append(AuditRecord(
        "task:dual_arm_structure",
        PASS if structural_ok else FAIL,
        "two 7-DoF FR3 arms, two 2-joint hands, pot and stove bindings found"
        if structural_ok else "compiled topology does not match the expected dual-arm task",
        structure,
    ))
    records.append(AuditRecord(
        "task:canonical_xml", INCOMPLETE,
        "DuoBench carry_pot is composed by Python ModelComposer; upstream provides no canonical static task XML",
        {"task_source": "src/duobench/tasks/carry_pot.py"},
    ))
    records.append(AuditRecord(
        "task:geometry_payload", INCOMPLETE,
        "large robot/table/task meshes were intentionally omitted and replaced only for structural compile",
        {
            "placeholder_asset_count": len(placeholders),
            "placeholder_assets": placeholders,
            "geometry_validated": False,
        },
    ))
    try:
        import ingest_contracts
        has_robot_contract = hasattr(ingest_contracts, "RobotIngestContract")
    except Exception:
        has_robot_contract = False
    records.append(AuditRecord(
        "task:robot_ingest_contract",
        PASS if has_robot_contract else INCOMPLETE,
        "RobotIngestContract exists" if has_robot_contract else
        "RobotIngestContract is still absent; compile compatibility is not robot ingestion",
        {"available": has_robot_contract},
    ))
    records.append(AuditRecord(
        "task:object_gate_scope", PASS,
        "FR3 and Franka hand were compile-audited only; no object gate was called on either",
        {"object_gate_calls_on_robot_or_gripper": 0},
    ))
    measurements.update({
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nsite": int(model.nsite),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
        "neq": int(model.neq),
        "ntendon": int(model.ntendon),
        "left_arm_joint_count": len(left_arm),
        "right_arm_joint_count": len(right_arm),
        "left_gripper_joint_count": len(left_gripper),
        "right_gripper_joint_count": len(right_gripper),
        "actuator_names": actuator_names,
        "placeholder_asset_count": len(placeholders),
    })
    return _finish_task(records, measurements)


def _single_record_summary(record: AuditRecord) -> dict[str, Any]:
    counts = {status: 0 for status in STATUSES}
    counts[record.status] = 1
    return {
        "status": record.status,
        "counts": counts,
        "missing_records": [],
        "records": [record.to_dict()],
    }


def run_intake(source_root: Path | str,
               registry: Mapping[str, Mapping[str, Any]],
               path_maps: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run the bounded intake phases against an already verified source tree."""

    source_root = Path(source_root)
    license_files: dict[str, object] = {}
    for rel in LICENSE_PATHS:
        try:
            license_files[rel] = (source_root / rel).read_bytes()
        except FileNotFoundError:
            license_files[rel] = None
        except Exception as exc:  # noqa: BLE001 - audit status boundary
            license_files[rel] = exc
    license_records, lineage = audit_license_lineage(license_files)
    license_summary = summarize_records(license_records, required=LICENSE_CHECKS)

    exact_record = audit_exact_hash(
        source_root / OBJECT_MESH_REL,
        registry,
        path_maps=path_maps,
    )
    exact_summary = _single_record_summary(exact_record)
    object_audit = audit_duobench_object(source_root)
    task_audit = audit_dual_arm_structure(source_root)

    totals = {status: 0 for status in STATUSES}
    for summary in (
        license_summary,
        exact_summary,
        object_audit["summary"],
        task_audit["summary"],
    ):
        for status in STATUSES:
            totals[status] += int(summary["counts"][status])

    admitted = (
        license_summary["status"] == PASS
        and exact_summary["status"] == PASS
        and object_audit["summary"]["status"] == PASS
        and task_audit["summary"]["status"] == PASS
    )
    return {
        "schema": "duobench-bounded-intake-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repository": DUOBENCH_REPO,
            "commit": DUOBENCH_COMMIT,
            "source_root": str(source_root),
            "selected_object": "black_tri_cylinder",
            "selected_task": "carry_pot",
        },
        "lineage_manifest": lineage,
        "phases": {
            "license_lineage": license_summary,
            "exact_hash": exact_summary,
            "object": object_audit["summary"],
            "task_structure": task_audit["summary"],
        },
        "object": object_audit,
        "task_structure": task_audit,
        "totals": totals,
        "admission": "ADMITTED" if admitted else "NOT_ADMITTED",
    }


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        payload, indent=2, sort_keys=True, default=_json_default,
    ) + "\n")
    os.replace(temporary, path)


def _parse_path_maps(values: Iterable[str]) -> dict[str, str]:
    mappings: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"path map must be UPSTREAM=LOCAL, got {value!r}")
        upstream, local = value.split("=", 1)
        if not upstream or not local:
            raise ValueError(f"path map must have non-empty sides, got {value!r}")
        mappings[upstream.rstrip("/")] = local.rstrip("/")
    return mappings


def admission_exit_code(payload: Mapping[str, Any]) -> int:
    """A written audit is successful only when it actually admits the intake."""

    return 0 if payload.get("admission") == "ADMITTED" else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, help="fresh bounded-work directory")
    parser.add_argument("--out", help="JSON result path (default: WORK/intake.json)")
    parser.add_argument(
        "--registry", required=True,
        help="registry JSON path, or '-' to read it from stdin",
    )
    parser.add_argument(
        "--path-map", action="append", default=[], metavar="UPSTREAM=LOCAL",
        help="map registry upstream mesh paths to a read-only local mirror",
    )
    args = parser.parse_args(argv)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    output = Path(args.out) if args.out else work / "intake.json"
    source = work / "source"

    fetch_records = fetch_minimal_source(source)
    fetch_summary = summarize_records(
        fetch_records,
        required=[f"fetch:{path}" for path in MINIMAL_BLOBS],
    )
    if fetch_summary["status"] != PASS:
        payload = {
            "schema": "duobench-bounded-intake-v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source": {"repository": DUOBENCH_REPO, "commit": DUOBENCH_COMMIT},
            "phases": {"fetch": fetch_summary},
            "totals": fetch_summary["counts"],
            "admission": "NOT_ADMITTED",
        }
        _write_json(output, payload)
        print(output)
        return 2

    try:
        if args.registry == "-":
            import sys
            registry_bytes = sys.stdin.buffer.read()
            registry_origin = "stdin"
        else:
            registry_bytes = Path(args.registry).read_bytes()
            registry_origin = str(Path(args.registry).resolve())
        registry = json.loads(registry_bytes)
        if not isinstance(registry, dict):
            raise TypeError(f"registry root must be an object, got {type(registry).__name__}")
        registry_input = {
            "origin": registry_origin,
            "sha256": hashlib.sha256(registry_bytes).hexdigest(),
            "bytes": len(registry_bytes),
            "entries": len(registry),
        }
        path_maps = _parse_path_maps(args.path_map)
    except Exception as exc:  # noqa: BLE001 - crash must remain ERROR
        registry_record = AuditRecord(
            "registry:load", ERROR, f"{type(exc).__name__}: {exc}",
        )
        registry_summary = _single_record_summary(registry_record)
        payload = {
            "schema": "duobench-bounded-intake-v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source": {"repository": DUOBENCH_REPO, "commit": DUOBENCH_COMMIT},
            "phases": {"fetch": fetch_summary, "registry": registry_summary},
            "totals": {
                status: fetch_summary["counts"][status] + registry_summary["counts"][status]
                for status in STATUSES
            },
            "admission": "NOT_ADMITTED",
        }
        _write_json(output, payload)
        print(output)
        return 2

    payload = run_intake(source, registry, path_maps)
    payload["source"]["registry_input"] = registry_input
    payload["phases"] = {"fetch": fetch_summary, **payload["phases"]}
    for status in STATUSES:
        payload["totals"][status] += fetch_summary["counts"][status]
    _write_json(output, payload)
    print(output)
    return admission_exit_code(payload)


if __name__ == "__main__":
    raise SystemExit(main())
