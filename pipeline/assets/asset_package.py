#!/usr/bin/env python3
"""A loadable physics + appearance asset package, bound by content hashes.

Until now the two faces of an asset lived in different places with nothing
tying them together: CoACD wrote hull parts into a content-addressed directory,
Stage1 wrote a GS artifact into a run directory, and the appearance provenance
mentioned neither -- `grep coacd` over it returned zero.  Nothing could take an
asset id and produce the exact geometry, the exact hulls and the exact
rendering face that belong together, which is what an environment needs before
any of this can be consumed.

A package is one JSON manifest plus the files it names.  Every referenced file
carries its sha256, and `load_package` verifies each one, so the failures the
work plan requires fall out of the format rather than needing separate checks:

    a missing hull part          -> the file does not resolve      -> reject
    the wrong asset's geometry   -> canonical sha256 differs       -> reject
    a rescaled mesh              -> canonical sha256 differs       -> reject
    a swapped GS artifact        -> appearance sha256 differs      -> reject
    an edited MJCF               -> mjcf sha256 differs            -> reject

The manifest also records WHERE the physical properties came from, because
"density 800" with no provenance is a guess wearing a number's clothes.

Mass is the one quantity that needs its own check, and the obvious check is
wrong.  The intuition is that CoACD parts overlap and MuJoCo, inferring each
geom's mass from its own volume, double-counts the shared volume.  Measured on
this repo's three assets, the parts do **not** overlap at all: sampling 60k
points inside their bounding box, the volume covered by more than one part is
0.0%.

What is actually unsafe is the reference.  All three canonical meshes are
**not watertight**, and `trimesh.volume` on an open surface is a signed
divergence integral, not a volume -- for the bowl it comes out 4.6x smaller
than the solid the hulls represent.  Any density derived as
`mass / mesh_volume` is therefore meaningless, and so is any mass inferred from
it.  `inertial_consistency` refuses a non-watertight reference instead of
returning a confident ratio built on one, and `hull_overlap_fraction` measures
overlap directly rather than inferring it from volumes.

Both are why the packages write the benchmark's mass explicitly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

SCHEMA = "gen2sim2real_asset_package_v1"

_REQUIRED_TOP = ("schema", "asset_id", "physics", "appearance", "provenance")
_REQUIRED_PHYSICS = ("canonical_mesh", "mjcf", "collision_hulls", "properties")
_REQUIRED_APPEARANCE = ("artifact", "color_encoding", "T_object_splat")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ref(path: str | Path, root: Optional[Path] = None) -> dict:
    """A file reference: where it is, how big, and exactly which bytes."""
    p = Path(path)
    if not p.is_file():
        raise ValueError("cannot reference a missing file: %s" % p)
    rel = str(p.relative_to(root)) if root and root in p.parents else str(p)
    return {"path": rel, "bytes": p.stat().st_size, "sha256": file_sha256(p)}


def _resolve(ref: dict, root: Path) -> Path:
    p = Path(ref["path"])
    return p if p.is_absolute() else (root / p)


class PackageError(ValueError):
    """Raised when a package cannot be trusted; never downgraded to a warning."""


def build_package(
    asset_id: str,
    canonical_mesh: str | Path,
    mjcf: str | Path,
    collision_hulls,
    properties: dict,
    appearance_artifact: str | Path,
    color_encoding: str,
    T_object_splat,
    camera_manifest: Optional[str | Path] = None,
    qa_report: Optional[str | Path] = None,
    root: Optional[str | Path] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Assemble a manifest, hashing every file it names."""
    root = Path(root) if root else None
    hulls = [Path(h) for h in collision_hulls]
    if not hulls:
        raise PackageError(
            "%s: a package needs at least one collision hull; an empty list is "
            "how a scene ends up with no collider at all" % asset_id)
    if not isinstance(properties, dict) or not properties:
        raise PackageError("%s: properties must describe mass/friction and their "
                           "source" % asset_id)
    for key in ("mass_kg", "source"):
        if key not in properties:
            raise PackageError(
                "%s: properties.%s is required -- an unsourced number is a guess"
                % (asset_id, key))
    matrix = [[float(v) for v in row] for row in T_object_splat]
    if len(matrix) != 4 or any(len(r) != 4 for r in matrix):
        raise PackageError("%s: T_object_splat must be 4x4" % asset_id)

    manifest = {
        "schema": SCHEMA,
        "asset_id": str(asset_id),
        "physics": {
            "canonical_mesh": _ref(canonical_mesh, root),
            "mjcf": _ref(mjcf, root),
            "collision_hulls": [_ref(h, root) for h in hulls],
            "hull_count": len(hulls),
            "properties": dict(properties),
        },
        "appearance": {
            "artifact": _ref(appearance_artifact, root),
            "color_encoding": str(color_encoding),
            "T_object_splat": matrix,
        },
        "provenance": dict(extra or {}),
    }
    if camera_manifest is not None:
        manifest["appearance"]["camera_manifest"] = _ref(camera_manifest, root)
    if qa_report is not None:
        manifest["provenance"]["qa_report"] = _ref(qa_report, root)
    return manifest


def write_package(path: str | Path, manifest: dict) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return file_sha256(out)


def load_package(path: str | Path, *, expected_asset_id: Optional[str] = None,
                 verify_contents: bool = True) -> dict:
    """Load a manifest and verify every file it names still is what it was.

    ``verify_contents=False`` exists only for inspecting a manifest whose files
    are not present; it must never be used on a path that will be simulated.
    """
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError("cannot read asset package %s: %s" % (path, exc)) from exc
    if not isinstance(manifest, dict):
        raise PackageError("asset package must be a JSON object")
    if manifest.get("schema") != SCHEMA:
        raise PackageError("unknown asset package schema: %r" % manifest.get("schema"))
    for key in _REQUIRED_TOP:
        if key not in manifest:
            raise PackageError("asset package is missing %r" % key)
    for key in _REQUIRED_PHYSICS:
        if key not in manifest["physics"]:
            raise PackageError("asset package physics is missing %r" % key)
    for key in _REQUIRED_APPEARANCE:
        if key not in manifest["appearance"]:
            raise PackageError("asset package appearance is missing %r" % key)
    if expected_asset_id is not None and manifest["asset_id"] != expected_asset_id:
        raise PackageError(
            "asset id mismatch: package declares %r, caller expected %r"
            % (manifest["asset_id"], expected_asset_id))
    if not manifest["physics"]["collision_hulls"]:
        raise PackageError("%s: package declares no collision hulls"
                           % manifest["asset_id"])

    if verify_contents:
        root = manifest_path.parent
        refs = [("canonical_mesh", manifest["physics"]["canonical_mesh"]),
                ("mjcf", manifest["physics"]["mjcf"]),
                ("appearance artifact", manifest["appearance"]["artifact"])]
        refs += [("collision hull %d" % i, h) for i, h
                 in enumerate(manifest["physics"]["collision_hulls"])]
        for name, ref in manifest["appearance"].items():
            if name == "camera_manifest":
                refs.append(("camera manifest", ref))
        for label, ref in refs:
            target = _resolve(ref, root)
            if not target.is_file():
                raise PackageError("%s: %s is missing at %s"
                                   % (manifest["asset_id"], label, target))
            observed = file_sha256(target)
            if observed != ref["sha256"]:
                raise PackageError(
                    "%s: %s content changed -- declared %s, found %s"
                    % (manifest["asset_id"], label, ref["sha256"][:12],
                       observed[:12]))
    return manifest


def inertial_consistency(inferred_mass_kg: float, reference_volume_m3: float,
                         density_kg_m3: float, *, reference_is_watertight: bool,
                         tolerance: float = 0.05) -> dict:
    """Compare an inferred mass against a reference volume -- if there is one.

    ``reference_is_watertight`` is required and not a default.  A non-watertight
    mesh has no volume for this purpose, and comparing against its
    divergence-integral pretends otherwise: on this repo's bowl that number is
    4.6x too small, which would read as a dramatic mass error that is really a
    broken denominator.
    """
    if not reference_is_watertight:
        return {"verdict": "NOT_APPLICABLE",
                "reason": ("reference mesh is not watertight, so it has no "
                           "volume to compare against"),
                "inferred_kg": float(inferred_mass_kg)}
    expected = float(reference_volume_m3) * float(density_kg_m3)
    if expected <= 0.0:
        return {"verdict": "ERROR", "reason": "non-positive expected mass",
                "expected_kg": expected, "inferred_kg": float(inferred_mass_kg)}
    ratio = float(inferred_mass_kg) / expected
    ok = abs(ratio - 1.0) <= float(tolerance)
    return {
        "verdict": "PASS" if ok else "FAIL",
        "expected_kg": expected, "inferred_kg": float(inferred_mass_kg),
        "ratio": ratio, "tolerance": float(tolerance),
        "reason": "" if ok else "inferred mass is %.3fx the reference" % ratio,
    }


def hull_overlap_fraction(part_meshes, samples: int = 60000, seed: int = 0) -> dict:
    """Measure how much volume the parts cover more than once.

    Directly, by sampling: inferring it from summed volumes cannot separate
    "the parts overlap" from "the reference volume is wrong", and on this repo's
    assets it was the reference that was wrong.

    ``part_meshes`` are objects exposing ``bounds`` and ``contains`` (trimesh).
    """
    import numpy as _np

    if not part_meshes:
        return {"verdict": "ERROR", "reason": "no parts given"}
    lo = _np.min([p.bounds[0] for p in part_meshes], axis=0)
    hi = _np.max([p.bounds[1] for p in part_meshes], axis=0)
    rng = _np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(int(samples), 3))
    counts = _np.zeros(len(pts), dtype=int)
    for part in part_meshes:
        counts += part.contains(pts).astype(int)
    box = float(_np.prod(hi - lo))
    union = float((counts >= 1).mean()) * box
    multi = float((counts >= 2).mean()) * box
    fraction = multi / union if union > 0 else 0.0
    return {"verdict": "PASS" if fraction <= 0.01 else "FAIL",
            "union_volume_m3": union, "multiply_counted_m3": multi,
            "overlap_fraction": fraction, "samples": int(samples),
            "reason": "" if fraction <= 0.01 else
                      "%.1f%% of the occupied volume is covered by more than one "
                      "part; density-inferred mass would double-count it"
                      % (100.0 * fraction)}
