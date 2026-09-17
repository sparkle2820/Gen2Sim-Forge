#!/usr/bin/env python3
"""Dedup keys for the asset library: is this thing already in here?

`CONTEXT.md` fixes the vocabulary; this makes the keys computable. The rule the
keys have to serve is:

    Benchmark 名称不等于资产族。同一 mesh 的不同纹理、尺度、姿态只是 variant。

## Why `sha256_file` is not enough

`coacd_asset_pipeline.sha256_file` already exists and hashes file BYTES. That is
the right key for "did this exact file change", and it stays. It cannot answer
"do these two benchmarks ship the same bowl", because the same mesh re-exported
from a different tool, at a different scale, or in a different resting pose is a
different byte string.

So there are two keys and they answer different questions:

    sha256_file      byte identity   — did the artifact change?
    geometry_hash    shape identity  — do we already own this shape?

## What `geometry_hash` is invariant to, and what that costs

Invariant to: file format, translation, uniform scale, and rotation.
Sensitive to: actual shape.

It is built from quantities that do not change under those transforms — the
sorted covariance eigenvalue ratios and a histogram of vertex distances from the
centroid, both normalised by RMS radius — rather than from canonicalised vertex
coordinates. PCA canonicalisation was the obvious alternative and was rejected:
its axis SIGNS are ambiguous, and for the near-symmetric objects that fill a
manipulation asset library (bowls, mugs, boxes) the ambiguity is the common case,
not the corner case.

## ⚠️ The hash is an EXACT pre-filter, not the matcher

An early version of this docstring claimed the quantisation was "coarse enough
that mesh re-export jitter does not change the key". **Measured, that is false**,
and mutation testing is what exposed it -- deleting the radial histogram left
every test green, which led to measuring what the descriptor actually does:

    cube vs sphere        (different shape)   eigenvalues 0.0117   histogram 0.7365
    cube vs cube resampled(same shape)        eigenvalues 0.0061   histogram 0.0105

Two things fall out. The histogram carries the discrimination (70x margin); the
eigenvalues barely separate that pair at all (2x). And at `QUANT=4` the step is
1e-4 while resampling alone moves the descriptor by 61 steps -- so **any**
re-export mints a new key, and the cube/sphere test was passing on sampling
noise rather than on shape.

So the two functions divide up like this:

    geometry_hash        exact key   — identical or rigidly transformed copies
    geometry_distance    tolerant    — the actual "do we own this shape" question

`geometry_hash` remains useful and remains cheap: it is a dict lookup, and on
LIBERO it caught every real duplicate because those are vertex-identical files.
It just cannot be the whole answer, and code that treats a hash miss as "we do
not own this" will re-import assets it already has.

⚠️ **This is a fingerprint, not a proof.** Two genuinely different shapes can
share one. That is the price of the invariances, and it means a hit is a claim
to be confirmed, not a conclusion. `measure_discrimination()` exists to keep the
false-positive rate an observed number rather than a hoped-for one; do not raise
`QUANT` without re-running it.

**Measured on LIBERO's 143 meshes (2026-08-15):** 117 distinct keys, 19 merge
groups, **0 confirmed false merges**. Nine were byte-identical or the same asset
shipped twice; the other ten were inspected by hand and are all genuine reuse --
`drawer_high/low/middle` is one drawer at three heights,
`wooden_cabinet_{bottom,middle,top}` one shelf, and `wooden_cabinet_base.obj`
and `wooden_shelf.obj` turn out to be the same 112-vertex mesh under two names
(identical extents to four decimals).

📌 The first version of `measure_discrimination` reported "19 colliding" and
that number answered the wrong question: a collision between two names for one
mesh is the key WORKING. It now separates merges it can verify from merges that
need a human.

## Scale is deliberately NOT distinguished

A 1:1 and a 1:2 copy of the same mesh get the same `geometry_hash`, because
`CONTEXT.md` calls that a variant. Physical scale still matters enormously to
simulation, so it is recorded as a separate field -- merged as one family, not
treated as one asset.
"""
from __future__ import annotations

import hashlib
import json
import os
import copy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

from appearance_manifest import APPEARANCE_KINDS, AppearanceAssetManifest

# Quantisation of the invariant descriptor before hashing. Coarse enough that
# mesh re-export jitter does not change the key, fine enough to separate
# different objects. Both directions are measured by `measure_discrimination`.
QUANT = 4
# Radial histogram resolution. More bins = more discriminating and more fragile
# to remeshing; 16 is what the measurement below was taken at.
RADIAL_BINS = 16


def _load_vertices(path: str) -> np.ndarray:
    """Vertices of a mesh file. OBJ is parsed directly so the common case needs
    no dependency; anything else goes through trimesh."""
    if path.lower().endswith(".obj"):
        verts = []
        with open(path, "r", errors="ignore") as fh:
            for line in fh:
                if line.startswith("v "):
                    parts = line.split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not verts:
            raise ValueError(f"{path}: no vertices")
        return np.asarray(verts, dtype=np.float64)
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    return np.asarray(mesh.vertices, dtype=np.float64)


def geometry_descriptor(vertices: np.ndarray) -> np.ndarray:
    """Rotation/translation/scale-invariant descriptor of a point set."""
    v = np.asarray(vertices, dtype=np.float64)
    v = v - v.mean(axis=0)
    rms = float(np.sqrt((v ** 2).sum(axis=1).mean()))
    if rms <= 0:
        raise ValueError("degenerate mesh: all vertices coincide")
    v = v / rms

    # Eigenvalues of the covariance: invariant to rotation, and the division by
    # rms above makes them invariant to uniform scale. Sorted, so eigenvector
    # ORDER (which is arbitrary for near-equal eigenvalues) never enters.
    eig = np.linalg.eigvalsh(np.cov(v.T))
    eig = np.sort(eig)[::-1]

    # Radial mass distribution: separates shapes that share a covariance --
    # a sphere and a cube of the same extent do not, but a cube and a
    # rounded cube nearly do, and this is what tells them apart.
    r = np.linalg.norm(v, axis=1)
    hist, _ = np.histogram(r, bins=RADIAL_BINS, range=(0.0, 3.0), density=False)
    hist = hist.astype(np.float64) / max(len(r), 1)

    return np.concatenate([eig, hist])


def geometry_hash(path_or_vertices) -> str:
    """Shape identity. Same shape at any pose or uniform scale -> same key."""
    v = (_load_vertices(path_or_vertices)
         if isinstance(path_or_vertices, (str, os.PathLike))
         else np.asarray(path_or_vertices, dtype=np.float64))
    d = np.round(geometry_descriptor(v), QUANT)
    return hashlib.sha256(d.tobytes()).hexdigest()[:16]


# --- Matching thresholds: measured, and NOT a single constant --------------
#
# The first version was one global `MATCH_TOL`, set from a single resampling
# pair at 0.05. Two measurements killed that design:
#
# 1. Noise scales with vertex count. Over 30 resampling pairs per size, the
#    WORST distance times sqrt(n) is roughly constant at 1.2-1.8:
#
#        n=200  max 0.1250      n=2000  max 0.0265     n=8000  max 0.0172
#        n=500  max 0.0620      n=4000  max 0.0260     n=20000 max 0.0119
#        n=1000 max 0.0430
#
# 2. The signal between SIMILAR BUT DISTINCT objects is about 0.11, measured on
#    LIBERO's own mugs: red_coffee_mug vs white_yellow_mug sit at 0.1077 and are
#    genuinely different meshes (5612 vs 4227 vertices). A flat 0.15 merged them.
#
# Put together: for a 4000-vertex mesh the noise is 0.026 and the signal 0.11, a
# 4x margin -- fine. For a 200-vertex mesh the noise is 0.125, which EXCEEDS the
# signal. At that resolution the descriptor cannot decide, and saying so is the
# only honest option.
NOISE_K = 2.0                 # tolerance = NOISE_K / sqrt(n); clears the 1.2-1.8 band
SIMILAR_OBJECT_FLOOR = 0.11   # measured on two distinct LIBERO mugs (0.1077)

# Kept because callers and tests reference it: the tolerance at a typical mesh
# size. Prefer `match_tolerance(n)` -- this constant is wrong for coarse meshes
# in the unsafe direction (too loose).
MATCH_TOL = 0.05


def match_tolerance(n_vertices: int) -> float:
    """Distance below which two meshes of this resolution are the same shape."""
    if n_vertices < 1:
        raise ValueError("n_vertices must be positive")
    return NOISE_K / float(np.sqrt(n_vertices))


def classify_match(distance: float, n_a: int, n_b: int) -> str:
    """SAME / UNCERTAIN / DISTINCT / UNDECIDABLE.

    Three-way rather than boolean, because the measurement above shows a real
    band where the descriptor genuinely does not know. A boolean would have to
    resolve that band by guessing, and guessing here means either re-importing
    geometry we own or discarding geometry we do not.

    UNDECIDABLE is returned when the coarser mesh's noise floor reaches the
    similar-object signal -- roughly below 330 vertices. Decimate less, or
    confirm by eye.
    """
    tol = match_tolerance(min(n_a, n_b))
    if tol >= SIMILAR_OBJECT_FLOOR:
        return "UNDECIDABLE"
    if distance <= tol:
        return "SAME"
    if distance < SIMILAR_OBJECT_FLOOR:
        return "UNCERTAIN"
    return "DISTINCT"


def _as_descriptor(x) -> np.ndarray:
    """Path, (N,3) vertices, or an already-computed descriptor -> descriptor.

    The first version of `geometry_distance` treated "not a path" as "already a
    descriptor" and so happily differenced two raw (N,3) vertex arrays, giving
    1.98 where the answer was 0.01. Dimensionality is the honest discriminator:
    vertices are 2-D with three columns, a descriptor is 1-D.
    """
    if isinstance(x, (str, os.PathLike)):
        return geometry_descriptor(_load_vertices(x))
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return geometry_descriptor(arr)
    if arr.ndim == 1 and arr.size == 3 + RADIAL_BINS:
        return arr
    raise ValueError(
        f"expected a path, (N,3) vertices, or a length-{3 + RADIAL_BINS} "
        f"descriptor; got array of shape {arr.shape}")


def geometry_distance(a, b) -> float:
    """L-inf distance between two descriptors. Below `MATCH_TOL` = same shape.

    Accepts paths or descriptors. This is the tolerant counterpart to
    `geometry_hash`, and it is the one to use when the question is "do we
    already own this shape" rather than "is this the same file".
    """
    return float(np.abs(_as_descriptor(a) - _as_descriptor(b)).max())


#: Bumped when the meaning of a collision key changes.  The version goes INTO
#: the hash input, so a v1 key and a v2 key for the same parts cannot collide --
#: which matters because the two answer different questions and a silent match
#: between them would be the hardest kind of wrong.
COLLISION_HASH_VERSION = 2


def collision_hash(part_paths: Iterable[str]) -> str:
    """Identity of a collision decomposition, including how its parts are arranged.

    Deliberately separate from `geometry_hash`: one visual mesh has many valid
    CoACD decompositions, and they are NOT the same thing physically. Part order
    is sorted out so a reordered directory listing does not mint a new key.

    v2, 2026-09-17.  v1 hashed only the sorted per-part `geometry_hash`es.  That
    hash centres and rms-normalises its input, so **each part's own pose is
    invisible to it**: move one part 5 cm away, rewrite its OBJ, and v1 returned
    the same key for a different object.  Reported by the horizontal track
    (PR #2, 2026-09-15) while checking collision identity on YCB.

    v2 hashes two things together:

      per-part shapes    the sorted `geometry_hash` of each part, as in v1 --
                         this is what distinguishes two decompositions that
                         occupy the same space but cut it differently;
      the assembly       `geometry_hash` of every part's vertices concatenated,
                         which is one point set and therefore invariant to a
                         rigid motion or uniform scaling of the WHOLE assembly
                         -- the invariance v1 was built for -- while changing as
                         soon as any part moves OR rotates relative to the rest.

    Both are needed.  The assembly term alone cannot tell one part from two
    parts that together fill the same volume; the per-part term alone is what
    was wrong.

    Known limit, stated rather than left to be discovered: `geometry_descriptor`
    weights by vertex count, so a part tessellated much more finely than its
    neighbours dominates the assembly term.  That is a property of the
    descriptor, not of this function, and it is the same weighting
    `geometry_hash` has always had.
    """
    paths = list(part_paths)
    if not paths:
        raise ValueError("collision_hash needs at least one part")
    parts = sorted(geometry_hash(p) for p in paths)
    assembly = geometry_hash(np.concatenate([_as_vertices(p) for p in paths]))
    payload = "|".join([f"v{COLLISION_HASH_VERSION}", *parts, assembly])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _as_vertices(path_or_vertices) -> np.ndarray:
    """Vertices of a part, whether it arrived as a path or as an array."""
    if isinstance(path_or_vertices, (str, os.PathLike)):
        return _load_vertices(str(path_or_vertices))
    return np.asarray(path_or_vertices, dtype=np.float64)


def _canonical_float_list(values, digits: int = 9) -> list[float]:
    return np.round(np.asarray(values, dtype=np.float64), digits).tolist()


def _canonical_quat(values) -> list[float]:
    quat = np.asarray(values, dtype=np.float64).copy()
    for value in quat:
        if abs(value) > 1e-12:
            if value < 0:
                quat *= -1.0
            break
    return _canonical_float_list(quat)


def mjcf_collision_scheme(xml_path: str) -> dict:
    """Hash one *compiled* MJCF collision scheme.

    LIBERO keeps 56 historical ``*_col.obj`` files, but most shipped MJCFs use
    primitive boxes/capsules instead.  File counting therefore cannot answer
    collision identity.  MuJoCo compilation resolves defaults and Euler/quat
    conventions; this function then hashes only contact-enabled geoms, omitting
    names, declaration order and the movable root pose.
    """
    import mujoco
    import xml.etree.ElementTree as ET

    xml_path = os.path.abspath(os.path.expanduser(xml_path))
    model = mujoco.MjModel.from_xml_path(xml_path)

    def body_path(body_id: int) -> list[dict]:
        path = []
        current = int(body_id)
        while current > 0:
            parent = int(model.body_parentid[current])
            # The first body below world is the asset placement frame.  Its
            # pose/freejoint must not make a new collision identity.
            if parent == 0:
                break
            joints = []
            for jid in np.flatnonzero(np.asarray(model.jnt_bodyid) == current):
                joints.append({
                    "type": int(model.jnt_type[jid]),
                    "pos": _canonical_float_list(model.jnt_pos[jid]),
                    "axis": _canonical_float_list(model.jnt_axis[jid]),
                    "range": _canonical_float_list(model.jnt_range[jid]),
                    "limited": int(model.jnt_limited[jid]),
                })
            joints.sort(key=lambda item: json.dumps(item, sort_keys=True))
            path.append({
                "pos": _canonical_float_list(model.body_pos[current]),
                "quat": _canonical_quat(model.body_quat[current]),
                "joints": joints,
            })
            current = parent
        return list(reversed(path))

    descriptors = []
    collision_mesh_names = set()
    for gid in range(model.ngeom):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        data_id = int(model.geom_dataid[gid])
        mesh_fingerprint = None
        if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            if data_id < 0:
                raise ValueError(f"{xml_path}: mesh geom {gid} has no mesh data")
            start = int(model.mesh_vertadr[data_id])
            count = int(model.mesh_vertnum[data_id])
            mesh_fingerprint = geometry_hash(model.mesh_vert[start:start + count])
            mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, data_id)
            if mesh_name:
                collision_mesh_names.add(mesh_name)
        descriptors.append({
            "body_path": body_path(int(model.geom_bodyid[gid])),
            "type": int(model.geom_type[gid]),
            "size": _canonical_float_list(model.geom_size[gid]),
            "pos": _canonical_float_list(model.geom_pos[gid]),
            "quat": _canonical_quat(model.geom_quat[gid]),
            "mesh_geometry_hash": mesh_fingerprint,
            "contype": int(model.geom_contype[gid]),
            "conaffinity": int(model.geom_conaffinity[gid]),
            "condim": int(model.geom_condim[gid]),
            "margin": round(float(model.geom_margin[gid]), 9),
            "gap": round(float(model.geom_gap[gid]), 9),
        })
    if not descriptors:
        raise ValueError(f"{xml_path}: compiled model has no contact-enabled geoms")
    descriptors.sort(key=lambda item: json.dumps(item, sort_keys=True))
    digest = hashlib.sha256(
        json.dumps(descriptors, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    mesh_sources = {}
    unresolved_mesh_names = []
    try:
        root = ET.parse(xml_path).getroot()
        compiler = root.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        for mesh in root.findall(".//asset/mesh"):
            name, file_name = mesh.get("name"), mesh.get("file")
            if name and file_name:
                mesh_sources[name] = os.path.abspath(
                    os.path.join(os.path.dirname(xml_path), meshdir, file_name))
    except ET.ParseError as exc:
        raise ValueError(f"{xml_path}: cannot parse source XML after compile: {exc}") from exc
    resolved_sources = []
    for name in sorted(collision_mesh_names):
        source = mesh_sources.get(name)
        if source is None:
            unresolved_mesh_names.append(name)
        else:
            resolved_sources.append(source)
    return {
        "path": xml_path,
        "collision_hash": digest,
        "collision_geom_count": len(descriptors),
        "collision_mesh_count": sum(
            item["mesh_geometry_hash"] is not None for item in descriptors),
        "collision_mesh_sources": sorted(set(resolved_sources)),
        "unresolved_mesh_names": unresolved_mesh_names,
    }


def audit_mjcf_collision_library(
    xml_paths: Sequence[str],
    *,
    loose_collision_parts: Sequence[str],
) -> dict:
    """Measure collision families per MJCF and account for every failure/part."""
    schemes = []
    failures = []
    by_hash: Dict[str, list[str]] = {}
    referenced_meshes = set()
    unresolved_mesh_names = []
    for path in sorted(os.path.abspath(os.path.expanduser(p)) for p in xml_paths):
        try:
            scheme = mjcf_collision_scheme(path)
        except Exception as exc:  # noqa: BLE001 - audit must count, not drop
            failures.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
            continue
        schemes.append(scheme)
        by_hash.setdefault(scheme["collision_hash"], []).append(path)
        referenced_meshes.update(scheme["collision_mesh_sources"])
        unresolved_mesh_names.extend(
            {"path": path, "mesh": name}
            for name in scheme["unresolved_mesh_names"])
    loose = {os.path.abspath(os.path.expanduser(p)) for p in loose_collision_parts}
    referenced_loose = sorted(loose & referenced_meshes)
    return {
        "input_mjcf_files": len(xml_paths),
        "measured_schemes": len(schemes),
        "failed_schemes": len(failures),
        "distinct_collision_families": len(by_hash),
        "same_family_merges": sum(max(0, len(paths) - 1) for paths in by_hash.values()),
        "collision_family_groups": {
            key: sorted(paths) for key, paths in by_hash.items() if len(paths) > 1
        },
        "collision_mesh_sources": len(referenced_meshes),
        "unresolved_collision_mesh_names": unresolved_mesh_names,
        "loose_collision_part_files": len(loose),
        "loose_parts_referenced_by_mjcf": len(referenced_loose),
        "loose_parts_unreferenced": len(loose - referenced_meshes),
        "unreferenced_loose_parts": sorted(loose - referenced_meshes),
        "failures": failures,
        "coverage_boundary": (
            "A family is one successfully compiled MJCF collision scheme. "
            "Loose *_col files are inventory only and never become families."),
    }


def scene_key(fixture_names: Iterable[str], fixture_positions=None) -> str:
    """Room layout identity: the IMMOVABLE furniture and where it sits.

    ⚠️ Movable object placement must not be passed in. `CONTEXT.md`: "相同布局
    配不同物体摆放，是同一个 scene_key". The first version took a parameter
    called `layout_positions` with no such restriction, which would have keyed a
    kitchen by where the mug happened to be and minted a new scene per episode --
    the code contradicting the glossary written alongside it.

    ⚠️ Names and positions are sorted TOGETHER, as pairs. The first version
    sorted the names and left `fixture_positions` in the caller's order, which
    broke the pairing: `scene_key(["counter","sink"], [pA,pB])` and
    `scene_key(["sink","counter"], [pB,pA])` are the same room and produced
    DIFFERENT keys, while `(["sink","counter"], [pA,pB])` -- a genuinely
    different room, sink where the counter was -- produced the SAME key as the
    first. Both directions were wrong at once.

    📌 The test that should have caught it asserted the wrong thing: it compared
    two orderings while passing the SAME position list, so it demanded equality
    for a pair that ought to differ. `docs/15 §4`: a test that pins a wrong
    value is worse than no test, because the value then looks verified.
    """
    names = [str(n) for n in fixture_names]
    if fixture_positions is None:
        payload: Any = sorted(set(names))
    else:
        pos = np.round(np.asarray(fixture_positions, dtype=np.float64), 2)
        if len(pos) != len(names):
            raise ValueError(
                f"{len(names)} fixture names but {len(pos)} positions; a scene "
                f"key over a mismatched pairing is not an identity")
        paired = sorted(zip(names, [list(map(float, p)) for p in pos.tolist()]),
                        key=lambda t: (t[0], t[1]))
        payload = [[n for n, _ in paired], [q for _, q in paired]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def robot_key(robot: str, gripper: str, wrist_camera_pose=None) -> str:
    """Robot + gripper + wrist camera. All three, because wrist camera pose
    enters the observation: change it and a policy no longer transfers."""
    pose = (np.round(np.asarray(wrist_camera_pose, dtype=np.float64), 4).tolist()
            if wrist_camera_pose is not None else None)
    return hashlib.sha256(
        json.dumps([robot, gripper, pose], sort_keys=True).encode()
    ).hexdigest()[:16]


# --- variant / overlay / lineage: the three things P1 needs and the registry
# --- did not have ---------------------------------------------------------
#
# Measured 2026-08-20 against the P1 principles before writing any of this:
#
#   geometry_hash collapses scale / rotation / texture to one key   ✅ works
#     sphere, sphere x2, sphere rotated 0.7 rad, sphere re-textured
#     -> all four hash to 8007c740df327494
#   AssetRegistry.add returns the existing entry on a hit           ✅ works
#     two adds of the same shape -> one entry
#   the SECOND asset's distinguishing attributes                    ❌ DISCARDED
#     add(gh, scale=1.0) then add(gh, scale=2.0) keeps scale=1.0 and the 2.0 is
#     gone. That is not "variant is unimplemented", it is variant data being
#     silently dropped -- the same shape as every other defect this layer exists
#     to stop.
#   'variant' / 'overlay' in the module                             ❌ 0 occurrences
#
# So: a variant records what makes a copy different, an overlay records what
# makes a scene's dressing different, and neither opens a lineage. `CONTEXT.md`
# fixes both definitions and this is their executable form.

# Keys reserved in the registry file. Deliberately NOT 16-hex, so they can never
# collide with a geometry_hash and the file stays readable by older code that
# treats the whole dict as assets.
RESERVED_KEYS = ("__overlays__", "__meta__", "__scenes__", "__appearance__")

# Projects that RE-PACKAGE other people's geometry, and what they re-package.
# `docs/14 §2`. Recording a re-packager as the root of a lineage makes dedup
# happen per packager instead of per geometry, which is the one thing the
# lineage field exists to prevent -- so it is refused, by name.
REPACKAGERS = {
    "dexart": ["PartNet-Mobility"],
    "dexycb": ["YCB"],
    "maniskill": ["RoboCasa", "ReplicaCAD", "AI2-THOR"],
    "maniskill2": ["RoboCasa", "ReplicaCAD", "AI2-THOR"],
    "peract": ["RLBench"],
    "peract2": ["RLBench"],
    "robocasa365": ["RoboCasa"],
    "robocasa": ["Objaverse", "Luma.ai"],
    "vlabench": ["Objaverse", "RoboCasa", "Tripo.ai"],
    "bi-dexhands": ["YCB", "PartNet-Mobility"],
    "habitat": ["ReplicaCAD", "AI2-THOR", "HSSD"],
    "homerobot": ["ReplicaCAD", "AI2-THOR"],
    # docs/13 §2.1: LIBERO ships 14 HOPE + 11 scanned + 17 TurboSquid meshes and
    # produced none of them. Recording "LIBERO" as a root would dedup our own
    # baseline per packager -- and the scanned group is exactly where an overlap
    # with Google Scanned Objects would show up.
    "libero": ["HOPE", "Google Scanned Objects", "TurboSquid"],
    # BEHAVIOR / OmniGibson aggregate geometry whose identity remains with the
    # earliest upstream object or scene source.  Keeping BEHAVIOR-1K as a root
    # merely moves the duplicate one packaging layer upward.
    "behavior": ["AI2-THOR", "ReplicaCAD", "upstream asset source"],
    "behavior-1k": ["AI2-THOR", "ReplicaCAD", "upstream asset source"],
    "behavior1k": ["AI2-THOR", "ReplicaCAD", "upstream asset source"],
    "omnigibson": ["AI2-THOR", "ReplicaCAD", "upstream asset source"],
}

# What makes one copy of a mesh a different VARIANT. CONTEXT.md: 同一 mesh 的
# 不同纹理、尺度、姿态或灯光 —— 不是新物体，不建立新 lineage.
VARIANT_ATTRS = ("scale", "texture_sha256", "pose", "lighting")

# What makes one dressing of a scene a different OVERLAY. CONTEXT.md: 同一场景的
# 不同语言、任务、reward、随机种子或相机设置 —— 不是新场景.
#
# Extended 2026-08-21 for the LIBERO-plus perturbation axes. The added four are
# scene-level dressing, exactly like `camera` already was.
OVERLAY_ATTRS = ("language", "task", "reward", "seed", "camera",
                 "light", "background", "sensor", "robot_init")

# ⚠ `layout` is deliberately NOT an overlay attribute, and asking for one is
# refused by name. `CONTEXT.md`: scene_key IS 房间布局的标识, and 相同布局配不同
# 物体摆放 is the SAME scene_key. Change the layout and you have changed the
# thing the key is computed from -- that is a different SCENE, not a dressing of
# this one. Recording it as an overlay would hide a new scene inside an existing
# one, which is the scene-level form of re-importing geometry we already own.
# Direct consequence for LIBERO-plus: its layout perturbations mint new
# scene_keys and must go through `register_scene`, while its camera / light /
# background / robot-init / language / sensor perturbations are overlays.
NOT_OVERLAY_ATTRS = {
    "layout": "changes the fixtures the scene_key is computed from -- register a "
              "new scene with register_scene() instead",
    "texture": "attaches to a MESH, not a scene -- that is a variant "
               "(VARIANT_ATTRS.texture_sha256)",
    "scale": "attaches to a MESH, not a scene -- that is a variant",
    "pose": "attaches to a MESH, not a scene -- that is a variant",
}

# ── The variant / overlay boundary, stated once ───────────────────────────────
#
# The axis is WHAT IT ATTACHES TO, not what changes:
#
#     variant  -> a geometry_hash   one mesh, re-dressed  (texture/scale/pose/lighting)
#     overlay  -> a scene_key       one layout, re-dressed (language/task/reward/
#                                   seed/camera/light/background/sensor/robot_init)
#
# So "lighting" appears in BOTH vocabularies and means different things: relighting
# one object versus relighting the room. They are spelled differently on purpose
# (`lighting` for the mesh, `light` for the scene) so a mistyped call lands in
# `NOT_OVERLAY_ATTRS`/unknown-attribute territory rather than silently recording
# the wrong kind of thing.

# ── Appearance layer: real-looking pixels that are NOT physics ────────────────
#
# 3D Gaussian Splatting, NeRFs and video-generation output describe how a thing
# LOOKS. This pipeline is MuJoCo-authoritative: every physical verdict comes from
# a mesh. `CONTEXT.md` puts appearance differences in 视觉域, which is already the
# most expensive axis in this repo -- the render gap and 域内后训练 both went
# wrong there.
#
# So an appearance artifact must never become a geometry root. The guarantee is
# structural rather than conventional:
#
#   1. appearance records live in `self.appearance`, and NOTHING in this module
#      writes to `self.entries` from there -- so `lineage_chain`, `find_similar`,
#      `accept_if_new` and every dedup path cannot reach them;
#   2. their keys are prefixed `app:`, which can never equal a geometry_hash
#      (16 lowercase hex), so an appearance key handed to `add()` is refused by
#      shape alone;
#   3. `add()` refuses a known appearance producer by name and says where to go.
#
# ⚠ What this does NOT guarantee: a caller who computes a 16-hex key over a splat
# and declares `source="ycb"` can still get it into `entries`. No registry can
# stop a caller who lies about provenance. What it stops is the ACCIDENT -- the
# splat pipeline reaching for the only recording API that exists, which is what
# happens today because there is no other one.
APPEARANCE_SOURCES = {
    "gaussian_splat", "gsplat", "anysplat", "3dgs", "nerf", "instant-ngp",
    "vid2scene", "generated_video", "video_diffusion", "splat",
}
APPEARANCE_PREFIX = "app:"


def _appearance_key(
    base_key: str,
    kind: str,
    artifact_sha256: str,
    extra: Mapping[str, Any],
) -> str:
    """Bind an appearance key to its base, representation, bytes, and typed metadata."""
    encoded = json.dumps(
        [base_key, kind, artifact_sha256, sorted(extra.items())],
        sort_keys=True,
        default=str,
    ).encode()
    return APPEARANCE_PREFIX + hashlib.sha256(encoded).hexdigest()[:16]


# Unified identity-resolution verdicts.  These describe IDENTITY only.  A
# DISTINCT object is a new candidate family, not an ingested/PASS asset; it still
# has to satisfy ``ingest_contracts.assert_ingested`` and all eight gates.
SAME_FAMILY = "SAME_FAMILY"
DERIVED = "DERIVED"
VARIANT = "VARIANT"
OVERLAY = "OVERLAY"
DISTINCT = "DISTINCT"
REFUSED = "REFUSED"
INCOMPLETE = "INCOMPLETE"
ERROR = "ERROR"
IDENTITY_STATUSES = frozenset({
    SAME_FAMILY, DERIVED, VARIANT, OVERLAY, DISTINCT, REFUSED, INCOMPLETE, ERROR,
})
IDENTITY_SCHEMA_VERSION = 1
IDENTITY_KINDS = frozenset({
    "OBJECT", "COLLISION", "DERIVED", "VARIANT", "OVERLAY", "SCENE",
    "ROBOT", "REAL_DATA_SCENE",
})
DERIVATION_KINDS = frozenset({
    "coacd", "watertight_repair", "mesh_simplification", "backend_compile",
})

# These datasets share object identities with upstream object libraries.  A
# human-readable name is never enough: the canonical id and geometry hash must
# travel together.  Normalisation happens in ``_source_slug``.
OBJECT_ID_SOURCES = frozenset({
    "ycb", "dexycb", "dex-ycb", "bi-dexhands", "bidexhands",
    "dexgraspnet", "dex-graspnet", "graspnet", "graspnet-1billion",
})


@dataclass(frozen=True)
class IdentityVerdict:
    record_id: str
    status: str
    family_key: Optional[str] = None
    reason: str = ""
    merged_with: Optional[str] = None


class IdentityLedger:
    """Resolve all identity-bearing records through one fail-closed seam.

    The ledger is a candidate-identity index, not an admission registry.  It
    never runs CoACD or promotes a candidate past the eight asset gates.  Its
    small interface deliberately hides separate namespaces for visual geometry,
    collision schemes, scenes, robots, derived artifacts, variants and overlays.
    """

    def __init__(self, path: str):
        self.path = path
        self.state = self._empty_state()
        if path != ":memory:" and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    loaded = json.load(fh)
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"cannot load identity ledger {path}: {exc}") from exc
            self._validate_state(loaded)
            self.state = loaded

    @staticmethod
    def _empty_state() -> dict:
        return {
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "geometry_families": {},
            "object_ids": {},
            "collision_families": {},
            "derived_artifacts": {},
            "scene_families": {},
            "robot_families": {},
            "variant_records": {},
            "overlay_records": {},
            "records": {},
        }

    @staticmethod
    def _validate_state(state: Any) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("identity ledger must contain a JSON object")
        if state.get("schema_version") != IDENTITY_SCHEMA_VERSION:
            raise ValueError(
                f"identity ledger schema_version must be {IDENTITY_SCHEMA_VERSION}; "
                f"got {state.get('schema_version')!r}")
        required = set(IdentityLedger._empty_state()) - {"schema_version"}
        missing = sorted(required - set(state))
        bad = sorted(k for k in required if k in state and not isinstance(state[k], dict))
        if missing or bad:
            raise ValueError(
                f"identity ledger schema incomplete: missing={missing}, non-maps={bad}")

    @staticmethod
    def _stable_hash(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _source_slug(value: Any) -> str:
        return str(value or "").strip().lower().replace("_", "-").replace(" ", "-")

    @staticmethod
    def _digest_ok(value: Any) -> bool:
        text = str(value or "")
        return len(text) in (16, 64) and all(c in "0123456789abcdef" for c in text)

    @staticmethod
    def _geometry_family_key(record: Mapping[str, Any]) -> str:
        # Benchmark is intentionally absent.  This one line is the executable
        # form of "benchmark name != asset family".
        return "geometry:" + str(record["geometry_hash"])

    @staticmethod
    def _collision_family_key(record: Mapping[str, Any]) -> str:
        # Prefixing prevents a raw digest collision from crossing the visual /
        # collision seam.  The two hashes answer different questions.
        return "collision:" + str(record["collision_hash"])

    @staticmethod
    def _canonical_id_key(record: Mapping[str, Any]) -> Optional[str]:
        namespace = str(record.get("object_id_namespace") or "").strip()
        object_id = str(record.get("canonical_object_id") or "").strip()
        if not namespace and not object_id:
            return None
        if not namespace or not object_id:
            return "<incomplete>"
        return f"{namespace}:{object_id}"

    @staticmethod
    def _lineage_refusal(record: Mapping[str, Any]) -> Optional[str]:
        lineage = record.get("upstream_lineage")
        if not isinstance(lineage, list) or not lineage:
            return "upstream_lineage is required and must start at the original asset root"
        try:
            assert_lineage_is_rooted(str(record.get("source") or "<source>"), lineage)
        except ValueError as exc:
            return str(exc)
        return None

    @staticmethod
    def _real_scene_refusal(record: Mapping[str, Any]) -> Optional[str]:
        reconstruction = record.get("reconstruction_3d")
        licence = record.get("asset_license")
        if not isinstance(reconstruction, Mapping):
            return ("a real location/video/episode is not a reusable simulation scene; "
                    "an explicit 3D reconstruction is required")
        if not IdentityLedger._digest_ok(reconstruction.get("artifact_sha256")):
            return "3D reconstruction requires a pinned artifact_sha256"
        if not isinstance(licence, Mapping):
            return "3D reconstruction also requires an explicit asset license"
        scope = str(licence.get("scope") or "").lower()
        code = str(licence.get("code") or "").upper()
        if scope not in {"assets", "assets_and_code"}:
            return "asset license scope must explicitly cover assets"
        if not code or code in {"UNKNOWN", "UNDECLARED"}:
            return "UNKNOWN/UNDECLARED asset license cannot create a simulation scene"
        return None

    @staticmethod
    def _robot_key_from_record(record: Mapping[str, Any]) -> str:
        return robot_key(str(record["robot"]), str(record["gripper"]),
                         record["wrist_camera_pose"])

    @staticmethod
    def _missing(record: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
        return [name for name in fields
                if name not in record or record[name] in (None, "", [], {})]

    def _stored_verdict(self, record_id: str) -> IdentityVerdict:
        value = self.state["records"][record_id]["verdict"]
        return IdentityVerdict(**value)

    def _store(self, record: Mapping[str, Any], verdict: IdentityVerdict,
               payload_sha256: str) -> IdentityVerdict:
        if verdict.status not in IDENTITY_STATUSES:
            raise AssertionError(f"unknown identity status {verdict.status!r}")
        self.state["records"][verdict.record_id] = {
            "payload_sha256": payload_sha256,
            "verdict": {
                "record_id": verdict.record_id,
                "status": verdict.status,
                "family_key": verdict.family_key,
                "reason": verdict.reason,
                "merged_with": verdict.merged_with,
            },
        }
        self.save()
        return verdict

    def _incomplete(self, record_id: str, fields: Sequence[str]) -> IdentityVerdict:
        return IdentityVerdict(
            record_id, INCOMPLETE,
            reason=f"required identity fields are absent: {sorted(fields)}")

    def resolve(self, record: Any) -> IdentityVerdict:
        """Adjudicate one record without turning absence or errors into DISTINCT."""
        if not isinstance(record, Mapping):
            return IdentityVerdict(
                "<invalid-record>", ERROR,
                reason=f"identity record must be an object, got {type(record).__name__}")
        record_id = str(record.get("record_id") or "")
        if not record_id:
            return IdentityVerdict(
                "<missing-record-id>", INCOMPLETE,
                reason="required identity fields are absent: ['record_id']")
        try:
            payload_sha256 = self._stable_hash(record)
        except (TypeError, ValueError) as exc:
            return IdentityVerdict(record_id, ERROR, reason=f"record is not serialisable: {exc}")
        old = self.state["records"].get(record_id)
        if old:
            if old.get("payload_sha256") == payload_sha256:
                return self._stored_verdict(record_id)
            return IdentityVerdict(
                record_id, REFUSED,
                reason="record_id was reused for different identity bytes")

        declared = str(record.get("declared_status") or "").upper()
        if declared == "ERROR":
            verdict = IdentityVerdict(record_id, ERROR, reason="source record declared ERROR")
            return self._store(record, verdict, payload_sha256)
        if declared == "REFUSED":
            verdict = IdentityVerdict(record_id, REFUSED, reason="source record was refused")
            return self._store(record, verdict, payload_sha256)
        if declared in {"BLOCKED", "INCOMPLETE"}:
            verdict = IdentityVerdict(
                record_id, INCOMPLETE,
                reason=f"source record is {declared}; no identity may be minted")
            return self._store(record, verdict, payload_sha256)

        kind = str(record.get("kind") or "").upper()
        if not kind:
            verdict = self._incomplete(record_id, ["kind"])
            return self._store(record, verdict, payload_sha256)
        if kind not in IDENTITY_KINDS:
            verdict = IdentityVerdict(
                record_id, REFUSED,
                reason=f"unknown identity kind {kind!r}; known={sorted(IDENTITY_KINDS)}")
            return self._store(record, verdict, payload_sha256)
        # A producer must not evade the derived-asset rules by labelling a
        # CoACD/repair/simplification/backend artifact as OBJECT.  These fields
        # are reserved for the DERIVED seam, where ``derived_from`` is required
        # and the root object family is retained.
        if kind != "DERIVED" and (
                record.get("derivation") is not None
                or record.get("derived_from") is not None):
            verdict = IdentityVerdict(
                record_id, REFUSED,
                reason=("derivation/derived_from fields require kind DERIVED; "
                        "a derived artifact cannot open an object lineage"))
            return self._store(record, verdict, payload_sha256)
        try:
            handler = getattr(self, f"_resolve_{kind.lower()}")
            verdict = handler(record)
        except Exception as exc:  # noqa: BLE001 - collapse unexpected failures to ERROR
            verdict = IdentityVerdict(
                record_id, ERROR,
                reason=f"identity resolver error: {type(exc).__name__}: {exc}")
        return self._store(record, verdict, payload_sha256)

    def resolve_atomic(
        self,
        records: Sequence[Mapping[str, Any]],
        accepted_statuses: Sequence[Sequence[str]],
    ) -> list[IdentityVerdict]:
        """Resolve a dependent batch without persisting a successful prefix.

        Importing one physical object creates three linked claims (visual,
        collision, derivation).  Calling :meth:`resolve` three times directly
        allowed a rejected third claim to leave the first two in the ledger.
        Stage against a memory ledger, validate every verdict, then replace the
        state and persist once.
        """
        if len(records) != len(accepted_statuses):
            raise ValueError("records and accepted_statuses must have equal length")
        staged = IdentityLedger(":memory:")
        staged.state = copy.deepcopy(self.state)
        verdicts: list[IdentityVerdict] = []
        for record, allowed in zip(records, accepted_statuses):
            verdict = staged.resolve(record)
            verdicts.append(verdict)
            if verdict.status not in set(allowed):
                raise ValueError(
                    f"identity batch refused at {verdict.record_id}: "
                    f"{verdict.status}: {verdict.reason}")
        previous = self.state
        self.state = staged.state
        try:
            self.save()
        except Exception:
            self.state = previous
            raise
        return verdicts

    def _resolve_object(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        missing = self._missing(record, ("source", "upstream_lineage", "geometry_hash"))
        if missing:
            return self._incomplete(rid, missing)
        if not self._digest_ok(record.get("geometry_hash")):
            return IdentityVerdict(rid, INCOMPLETE, reason="geometry_hash must be 16/64 lowercase hex")
        lineage_error = self._lineage_refusal(record)
        if lineage_error:
            return IdentityVerdict(rid, REFUSED, reason=lineage_error)

        source = self._source_slug(record.get("source"))
        id_key = self._canonical_id_key(record)
        if id_key == "<incomplete>":
            return self._incomplete(rid, ["object_id_namespace", "canonical_object_id"])
        if source in OBJECT_ID_SOURCES:
            missing_ids = self._missing(
                record, ("object_id_namespace", "canonical_object_id", "source_object_id"))
            if missing_ids:
                return self._incomplete(rid, missing_ids)

        family_key = self._geometry_family_key(record)
        if id_key:
            indexed = self.state["object_ids"].get(id_key)
            if indexed and indexed != family_key:
                return IdentityVerdict(
                    rid, REFUSED, family_key=family_key, merged_with=indexed,
                    reason=(f"canonical object id {id_key!r} already maps to {indexed}; "
                            f"different geometry_hash {record['geometry_hash']!r} conflicts"))

        family = self.state["geometry_families"].get(family_key)
        if family and id_key and family.get("canonical_object_ids"):
            known_ids = set(family["canonical_object_ids"])
            if id_key not in known_ids:
                alias_of = str(record.get("object_id_alias_of") or "")
                if alias_of not in known_ids:
                    return IdentityVerdict(
                        rid, REFUSED, family_key=family_key,
                        reason=(f"geometry_hash already belongs to canonical object ids "
                                f"{sorted(known_ids)}; new id {id_key!r} needs an explicit "
                                "object_id_alias_of confirmation"))

        status = SAME_FAMILY if family else DISTINCT
        if family is None:
            family = {
                "geometry_hash": str(record["geometry_hash"]),
                "first_record_id": rid,
                "benchmarks": [],
                "sources": [],
                "upstream_lineages": [],
                "canonical_object_ids": [],
                "object_aliases": [],
            }
            self.state["geometry_families"][family_key] = family
        for field, value in (("benchmarks", record.get("benchmark")),
                             ("sources", record.get("source"))):
            if value and value not in family[field]:
                family[field].append(value)
        lineage = list(record.get("upstream_lineage") or [])
        if lineage and lineage not in family["upstream_lineages"]:
            family["upstream_lineages"].append(lineage)
        if id_key:
            self.state["object_ids"][id_key] = family_key
            if id_key not in family["canonical_object_ids"]:
                family["canonical_object_ids"].append(id_key)
        self._record_object_alias(family, record)
        return IdentityVerdict(
            rid, status, family_key=family_key,
            merged_with=family["first_record_id"] if status == SAME_FAMILY else None,
            reason=("geometry_hash hit; benchmark/source recorded as provenance only"
                    if status == SAME_FAMILY
                    else "new geometry_hash candidate; asset gates have not run"))

    @staticmethod
    def _record_object_alias(family: dict, record: Mapping[str, Any]) -> None:
        source_object_id = record.get("source_object_id")
        if not source_object_id:
            return
        alias = {
            "source": str(record.get("source") or ""),
            "source_object_id": str(source_object_id),
            "canonical_object_id": str(record.get("canonical_object_id") or ""),
        }
        if alias not in family["object_aliases"]:
            family["object_aliases"].append(alias)

    def _resolve_collision(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        missing = self._missing(record, ("source", "geometry_hash", "collision_hash"))
        if missing:
            return self._incomplete(rid, missing)
        if not all(self._digest_ok(record.get(k)) for k in ("geometry_hash", "collision_hash")):
            return IdentityVerdict(rid, INCOMPLETE, reason="geometry_hash/collision_hash must be 16/64 lowercase hex")
        geometry_family = "geometry:" + str(record["geometry_hash"])
        if geometry_family not in self.state["geometry_families"]:
            return IdentityVerdict(
                rid, INCOMPLETE, family_key=geometry_family,
                reason="collision references an unresolved visual geometry family")
        family_key = self._collision_family_key(record)
        family = self.state["collision_families"].get(family_key)
        status = SAME_FAMILY if family else DISTINCT
        if family is None:
            family = {
                "collision_hash": str(record["collision_hash"]),
                "first_record_id": rid,
                "geometry_family_keys": [],
                "sources": [],
            }
            self.state["collision_families"][family_key] = family
        if geometry_family not in family["geometry_family_keys"]:
            family["geometry_family_keys"].append(geometry_family)
        source = str(record.get("source") or "")
        if source not in family["sources"]:
            family["sources"].append(source)
        return IdentityVerdict(
            rid, status, family_key=family_key,
            merged_with=family["first_record_id"] if status == SAME_FAMILY else None,
            reason="collision_hash namespace is independent from visual geometry")

    def _parent_family(self, parent: str) -> Optional[str]:
        if parent.startswith("geometry:") and parent in self.state["geometry_families"]:
            return parent
        if parent.startswith("collision:") and parent in self.state["collision_families"]:
            roots = self.state["collision_families"][parent]["geometry_family_keys"]
            return roots[0] if len(roots) == 1 else parent
        if parent.startswith("derived:") and parent in self.state["derived_artifacts"]:
            return self.state["derived_artifacts"][parent]["root_family_key"]
        return None

    def _resolve_derived(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        missing = self._missing(
            record, ("source", "derivation", "artifact_hash", "derived_from"))
        if missing:
            return self._incomplete(rid, missing)
        derivation = str(record["derivation"])
        if derivation not in DERIVATION_KINDS:
            return IdentityVerdict(
                rid, REFUSED,
                reason=f"unknown derivation {derivation!r}; known={sorted(DERIVATION_KINDS)}")
        if not self._digest_ok(record.get("artifact_hash")):
            return IdentityVerdict(rid, INCOMPLETE, reason="artifact_hash must be 16/64 lowercase hex")
        parent = str(record["derived_from"])
        root_family = self._parent_family(parent)
        if root_family is None:
            return IdentityVerdict(
                rid, REFUSED,
                reason=f"derived_from {parent!r} is not an existing identity")
        artifact_key = "derived:" + str(record["artifact_hash"])
        existing = self.state["derived_artifacts"].get(artifact_key)
        if existing and (existing["derived_from"] != parent
                         or existing["derivation"] != derivation):
            return IdentityVerdict(
                rid, REFUSED, family_key=root_family,
                reason="derived artifact hash already has a different parent or derivation")
        self.state["derived_artifacts"].setdefault(artifact_key, {
            "artifact_hash": str(record["artifact_hash"]),
            "derivation": derivation,
            "derived_from": parent,
            "root_family_key": root_family,
            "first_record_id": rid,
        })
        return IdentityVerdict(
            rid, DERIVED, family_key=root_family,
            merged_with=parent,
            reason=f"{derivation} is a derived artifact and opens no object lineage")

    def _resolve_variant(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        if record.get("metadata_only") is True:
            missing = self._missing(record, ("source", "base"))
            if missing:
                return self._incomplete(rid, missing)
            key = "variant-meta:" + self._stable_hash(record)[:16]
            self.state["variant_records"].setdefault(key, dict(record))
            return IdentityVerdict(
                rid, VARIANT, family_key=str(record["base"]),
                reason="catalog metadata declares a variant; no geometry was materialised")
        missing = self._missing(record, ("source", "geometry_hash", "attributes"))
        if missing:
            return self._incomplete(rid, missing)
        family_key = "geometry:" + str(record["geometry_hash"])
        if family_key not in self.state["geometry_families"]:
            return IdentityVerdict(rid, INCOMPLETE, reason="variant base geometry is unresolved")
        attrs = record.get("attributes")
        if not isinstance(attrs, Mapping):
            return IdentityVerdict(rid, INCOMPLETE, reason="variant attributes must be an object")
        try:
            vk = variant_key(str(record["geometry_hash"]), **dict(attrs))
        except ValueError as exc:
            return IdentityVerdict(rid, REFUSED, family_key=family_key, reason=str(exc))
        key = "variant:" + vk
        self.state["variant_records"].setdefault(key, {
            "base_family_key": family_key, "source": record["source"],
            "attributes": dict(attrs), "first_record_id": rid,
        })
        return IdentityVerdict(rid, VARIANT, family_key=family_key, reason="variant opens no object lineage")

    def _resolve_overlay(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        if record.get("metadata_only") is True:
            missing = self._missing(record, ("source", "base"))
            if missing:
                return self._incomplete(rid, missing)
            key = "overlay-meta:" + self._stable_hash(record)[:16]
            self.state["overlay_records"].setdefault(key, dict(record))
            return IdentityVerdict(
                rid, OVERLAY, family_key=str(record["base"]),
                reason="catalog task/data/appearance metadata opens no asset lineage")
        missing = self._missing(record, ("source", "scene_key", "attributes"))
        if missing:
            return self._incomplete(rid, missing)
        family_key = "scene:" + str(record["scene_key"])
        if family_key not in self.state["scene_families"]:
            return IdentityVerdict(rid, INCOMPLETE, reason="overlay base scene is unresolved")
        attrs = record.get("attributes")
        if not isinstance(attrs, Mapping):
            return IdentityVerdict(rid, INCOMPLETE, reason="overlay attributes must be an object")
        try:
            ok = overlay_key(str(record["scene_key"]), **dict(attrs))
        except ValueError as exc:
            return IdentityVerdict(rid, REFUSED, family_key=family_key, reason=str(exc))
        key = "overlay:" + ok
        self.state["overlay_records"].setdefault(key, {
            "base_family_key": family_key, "source": record["source"],
            "attributes": dict(attrs), "first_record_id": rid,
        })
        return IdentityVerdict(rid, OVERLAY, family_key=family_key, reason="overlay opens no scene lineage")

    def _resolve_scene(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        missing = self._missing(record, ("source", "scene_key"))
        if missing:
            return self._incomplete(rid, missing)
        if not self._digest_ok(record.get("scene_key")):
            return IdentityVerdict(rid, INCOMPLETE, reason="scene_key must be 16/64 lowercase hex")
        family_key = "scene:" + str(record["scene_key"])
        family = self.state["scene_families"].get(family_key)
        status = SAME_FAMILY if family else DISTINCT
        if family is None:
            family = {"scene_key": str(record["scene_key"]), "first_record_id": rid,
                      "sources": []}
            self.state["scene_families"][family_key] = family
        source = str(record["source"])
        if source not in family["sources"]:
            family["sources"].append(source)
        return IdentityVerdict(
            rid, status, family_key=family_key,
            merged_with=family["first_record_id"] if status == SAME_FAMILY else None,
            reason="scene_key is derived from the room fixture layout only")

    def _resolve_real_data_scene(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        refusal = self._real_scene_refusal(record)
        if refusal:
            return IdentityVerdict(rid, REFUSED, reason=refusal)
        if self._missing(record, ("source", "scene_key")):
            return self._incomplete(rid, self._missing(record, ("source", "scene_key")))
        promoted = dict(record)
        promoted["kind"] = "SCENE"
        verdict = self._resolve_scene(promoted)
        return IdentityVerdict(
            rid, verdict.status, verdict.family_key,
            reason="licensed 3D reconstruction admitted as a scene candidate; gates have not run",
            merged_with=verdict.merged_with)

    def _resolve_robot(self, record: Mapping[str, Any]) -> IdentityVerdict:
        rid = str(record["record_id"])
        missing = self._missing(
            record, ("source", "robot", "gripper", "wrist_camera_pose"))
        if missing:
            return self._incomplete(rid, missing)
        try:
            raw_key = self._robot_key_from_record(record)
        except (TypeError, ValueError) as exc:
            return IdentityVerdict(rid, INCOMPLETE, reason=f"invalid robot identity: {exc}")
        family_key = "robot:" + raw_key
        family = self.state["robot_families"].get(family_key)
        status = SAME_FAMILY if family else DISTINCT
        if family is None:
            family = {
                "robot_key": raw_key, "first_record_id": rid,
                "robot": record["robot"], "gripper": record["gripper"],
                "wrist_camera_pose": _norm(record["wrist_camera_pose"]),
                "sources": [],
            }
            self.state["robot_families"][family_key] = family
        source = str(record["source"])
        if source not in family["sources"]:
            family["sources"].append(source)
        return IdentityVerdict(
            rid, status, family_key=family_key,
            merged_with=family["first_record_id"] if status == SAME_FAMILY else None,
            reason="robot identity includes robot, gripper, and wrist-camera pose")

    def summary(self) -> dict:
        counts = {status: 0 for status in sorted(IDENTITY_STATUSES)}
        for item in self.state["records"].values():
            counts[item["verdict"]["status"]] += 1
        return {
            "records": len(self.state["records"]),
            "status_counts": counts,
            "geometry_families": len(self.state["geometry_families"]),
            "object_ids": len(self.state["object_ids"]),
            "collision_families": len(self.state["collision_families"]),
            "derived_artifacts": len(self.state["derived_artifacts"]),
            "scene_families": len(self.state["scene_families"]),
            "robot_families": len(self.state["robot_families"]),
            "variants": len(self.state["variant_records"]),
            "overlays": len(self.state["overlay_records"]),
        }

    def object_aliases(self, family_key: str) -> list:
        family = self.state["geometry_families"].get(family_key)
        if family is None:
            raise ValueError(f"unknown geometry family {family_key!r}")
        return list(family["object_aliases"])

    def save(self) -> None:
        if self.path == ":memory:":
            return
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.state, fh, indent=2, sort_keys=True, ensure_ascii=False)
        os.replace(tmp, self.path)


def identity_ledger_path(registry_path: str, override: Optional[str]) -> str:
    """Stable sidecar path used by compatibility importers."""
    if override:
        return os.path.abspath(os.path.expanduser(override))
    base, ext = os.path.splitext(os.path.abspath(os.path.expanduser(registry_path)))
    return base + ".identity" + (ext or ".json")


def record_ingested_asset_identity(
    ledger: IdentityLedger,
    *,
    record_prefix: str,
    source: str,
    benchmark: str,
    upstream_lineage: Sequence[str],
    geometry_hash: str,
    collision_hash: str,
    object_id_namespace: Optional[str] = None,
    canonical_object_id: Optional[str] = None,
    source_object_id: Optional[str] = None,
) -> list[IdentityVerdict]:
    """Record one importer result in the unified identity ledger.

    The compatibility :class:`AssetRegistry` remains readable, but YCB/GSO now
    also pass through the seam that enforces canonical IDs and ``derived_from``.
    A collision scheme and its CoACD derivation are separate claims: the former
    may be shared by multiple visual families, while the latter remains tied to
    the visual input that produced it.
    """
    obj = {
        "record_id": f"{record_prefix}:object",
        "kind": "OBJECT",
        "source": source,
        "benchmark": benchmark,
        "upstream_lineage": list(upstream_lineage),
        "geometry_hash": geometry_hash,
    }
    for key, value in (
        ("object_id_namespace", object_id_namespace),
        ("canonical_object_id", canonical_object_id),
        ("source_object_id", source_object_id),
    ):
        if value is not None:
            obj[key] = value
    collision = {
        "record_id": f"{record_prefix}:collision",
        "kind": "COLLISION",
        "source": source,
        "geometry_hash": geometry_hash,
        "collision_hash": collision_hash,
    }
    derivation_digest = hashlib.sha256(
        json.dumps(
            ["coacd", geometry_hash, collision_hash],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    derived = {
        "record_id": f"{record_prefix}:coacd",
        "kind": "DERIVED",
        "source": "pipeline",
        "derivation": "coacd",
        "artifact_hash": derivation_digest,
        "derived_from": "geometry:" + geometry_hash,
    }
    return ledger.resolve_atomic(
        [obj, collision, derived],
        [
            (DISTINCT, SAME_FAMILY),
            (DISTINCT, SAME_FAMILY),
            (DERIVED,),
        ],
    )


def _looks_like_key(k: str) -> bool:
    """Reject only names in the reserved NAMESPACE that we do not know.

    An earlier version demanded every key be a 16-hex geometry_hash. That looked
    tighter and was wrong: `test_asset_registry.test_roundtrip_through_disk`
    stores an entry under the key 'k', and nothing in this codebase ever
    promised registry keys are hashes. The rule only has to keep the reserved
    names from colliding with asset keys, so it only polices the `__` namespace.
    """
    return not (k.startswith("__") and k not in RESERVED_KEYS)


def _is_appearance_key(k: str) -> bool:
    """Keys minted by `add_appearance`. They can never be a geometry_hash.

    ⚠️ The first version of the barrier demanded that every key handed to `add()`
    be 16 lowercase hex. That broke `test_asset_registry`'s fixtures (keys like
    'k' and 'abc123') -- and it CONTRADICTED a finding recorded earlier in this
    same effort: when `_looks_like_key` was first written it made the same demand,
    the same test caught it, and the conclusion was "nothing in this codebase ever
    promised registry keys are hashes". Re-introducing the constraint two hundred
    lines away was the same invention twice.
    The barrier only has to exclude the appearance NAMESPACE, so that is all it does.
    """
    return isinstance(k, str) and k.startswith(APPEARANCE_PREFIX)


def assert_not_appearance(source: str, upstream_lineage) -> None:
    """Refuse a known appearance producer at the geometry door, by name."""
    names = [str(source or "").lower()] + [str(x).lower() for x in (upstream_lineage or [])]
    hit = [n for n in names if n in APPEARANCE_SOURCES]
    if hit:
        raise ValueError(
            f"{hit} is an APPEARANCE producer and cannot enter the geometry "
            f"table. 3DGS / NeRF / generated video describe how a thing LOOKS; "
            f"this pipeline takes every physical verdict from a mesh. Use "
            f"add_appearance(base_key, kind) to attach it to the mesh or scene "
            f"it re-skins.")


def _norm(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [round(float(x), 6) for x in np.asarray(value, dtype=np.float64).ravel()]
    if isinstance(value, float):
        return round(value, 6)
    return value


def variant_key(geometry_hash_: str, **attrs) -> str:
    """Identity of one variant of a shape. Unknown attribute names are refused.

    Refused rather than accepted-and-ignored: a caller passing `texture=` instead
    of `texture_sha256=` would otherwise mint one key for every call and the
    variant table would grow without bound while looking correct.
    """
    unknown = [k for k in attrs if k not in VARIANT_ATTRS]
    if unknown:
        raise ValueError(
            f"unknown variant attributes {unknown}; a variant is defined by "
            f"{list(VARIANT_ATTRS)} (CONTEXT.md). Anything else is either a new "
            f"asset or a derived asset, and both take a different code path.")
    payload = {k: _norm(v) for k, v in sorted(attrs.items()) if v is not None}
    if not payload:
        raise ValueError(
            "a variant with no distinguishing attribute is the asset itself; "
            "recording it would make every re-import look like a new variant")
    return hashlib.sha256(
        json.dumps([geometry_hash_, payload], sort_keys=True).encode()
    ).hexdigest()[:16]


def overlay_key(scene_key_: str, **attrs) -> str:
    """Identity of one overlay on a scene. Same refusal rule as `variant_key`."""
    misplaced = {k: NOT_OVERLAY_ATTRS[k] for k in attrs if k in NOT_OVERLAY_ATTRS}
    if misplaced:
        raise ValueError(
            "these are not scene overlays: "
            + "; ".join(f"{k!r} {why}" for k, why in misplaced.items()))
    unknown = [k for k in attrs if k not in OVERLAY_ATTRS]
    if unknown:
        raise ValueError(
            f"unknown overlay attributes {unknown}; an overlay is defined by "
            f"{list(OVERLAY_ATTRS)} (CONTEXT.md)")
    payload = {k: _norm(v) for k, v in sorted(attrs.items()) if v is not None}
    if not payload:
        raise ValueError("an overlay with no distinguishing attribute is the scene itself")
    return hashlib.sha256(
        json.dumps([scene_key_, payload], sort_keys=True).encode()
    ).hexdigest()[:16]


def assert_lineage_is_rooted(source: str, upstream_lineage: list) -> None:
    """The first element must be a ROOT, not a project that re-packaged one.

    `docs/14 §2` maps the re-packagers. This is the check that makes
    `upstream_lineage` a chain rather than a label: recording `["ManiSkill"]`
    dedups per packager and re-imports RoboCasa's geometry under a new name.
    """
    if not upstream_lineage:
        raise ValueError(f"{source}: upstream_lineage is required")
    root = str(upstream_lineage[0]).strip().lower()
    if root in REPACKAGERS:
        raise ValueError(
            f"{source}: upstream_lineage starts at {upstream_lineage[0]!r}, which "
            f"RE-PACKAGES {REPACKAGERS[root]} rather than producing geometry. "
            f"Record the original root first, e.g. "
            f"{[REPACKAGERS[root][0], upstream_lineage[0]]} -- otherwise dedup "
            f"happens per packager instead of per geometry (docs/14 §2).")


class AssetRegistry:
    """Append-only record of what we already own, keyed by shape.

    `derived_from` is required for anything produced from another asset. CoACD
    decompositions, watertight repairs, decimations and backend compiles are
    derived -- they attach to an existing lineage rather than starting one.
    """

    def __init__(self, path: str):
        self.path = path
        self.entries: Dict[str, dict] = {}
        self.overlays: Dict[str, dict] = {}
        self.scenes: Dict[str, dict] = {}
        self.appearance: Dict[str, dict] = {}
        if os.path.isfile(path):
            raw = json.load(open(path))
            self.overlays = raw.pop("__overlays__", {}) or {}
            self.scenes = raw.pop("__scenes__", {}) or {}
            self.appearance = raw.pop("__appearance__", {}) or {}
            raw.pop("__meta__", None)
            bad = [k for k in raw if not _looks_like_key(k)]
            if bad:
                raise ValueError(
                    f"{path}: unknown reserved-namespace keys {bad[:5]}. Names "
                    f"starting with '__' belong to the registry format; refusing "
                    f"to load one this version does not understand.")
            self.entries = raw

    def lookup(self, gh: str) -> Optional[dict]:
        return self.entries.get(gh)

    def add(self, gh: str, *, source: str, upstream_lineage: list,
            license: str, derived_from: Optional[str] = None,
            scale: Optional[float] = None, **extra) -> dict:
        """Record an asset. Returns the existing entry on a `geometry_hash` hit.

        A hit does not merge blindly: the caller gets the existing entry back and
        must decide whether this really is the same shape (see the fingerprint
        caveat in the module docstring) or a collision worth investigating.
        """
        if not upstream_lineage:
            raise ValueError(
                f"{source}: upstream_lineage is required. Re-packagers "
                f"(ManiSkill, BEHAVIOR, OmniGibson) must record the ORIGINAL "
                f"source, or dedup happens per packager instead of per geometry."
            )
        assert_not_appearance(source, upstream_lineage)
        if _is_appearance_key(gh):
            raise ValueError(
                f"{gh!r} is an APPEARANCE key ({APPEARANCE_PREFIX!r} prefix) and "
                f"cannot enter the geometry table; use add_appearance().")
        assert_lineage_is_rooted(source, upstream_lineage)
        if gh in self.entries:
            # ⚠ The old behaviour returned here and DROPPED everything the caller
            # passed. Measured: add(gh, scale=1.0) then add(gh, scale=2.0) kept
            # 1.0 and lost 2.0 without a word. CONTEXT.md calls the second one a
            # variant, so it is recorded as one instead of discarded.
            existing = self.entries[gh]
            # ⚠ Derived from VARIANT_ATTRS, never hand-listed. The hand-listed
            # version covered "scale" and "texture_sha256" only, so a second
            # copy differing in `pose` or `lighting` -- both declared supported
            # right there in VARIANT_ATTRS -- was silently discarded.
            # `test_duplicate_path_covers_VARIANT_ATTRS` fails if this drifts again.
            incoming = dict(extra)
            incoming["scale"] = scale
            attrs = {k: incoming.get(k) for k in VARIANT_ATTRS
                     if incoming.get(k) is not None}
            if any(existing.get(k) != v for k, v in attrs.items()):
                self.add_variant(gh, source=source, **attrs)
            # ⚠ A second SOURCE for one geometry is not a variant -- the shape is
            # identical, the provenance is not. Dropping it lost real, measured
            # information: three GSO models hash bit-for-bit to LIBERO assets
            # (descriptor distance 0.00000), and before this the registry kept
            # only whichever source happened to arrive first. `license` in
            # particular cannot be inherited from the other source: LIBERO's
            # asset licence is UNDECLARED while GSO's is CC BY 4.0, and which
            # one applies depends on which copy you actually redistribute.
            self._record_source_alias(gh, source, license, upstream_lineage)
            return existing
        self.entries[gh] = {
            "source": source,
            "upstream_lineage": list(upstream_lineage),
            "license": license,
            "derived_from": derived_from,
            "scale": scale,
            "variants": {},
            # Every provenance this geometry has been seen under, first-seen
            # first. The top-level source/license/upstream_lineage stay as the
            # first one so existing readers keep working; anything that needs
            # the whole picture reads this.
            "source_aliases": [{"source": source, "license": license,
                                "upstream_lineage": list(upstream_lineage)}],
            **extra,
        }
        return self.entries[gh]

    def _record_source_alias(self, gh: str, source: str, license: str,
                             upstream_lineage: list) -> bool:
        """Append a provenance we have not seen for this geometry. Returns True if new."""
        e = self.entries[gh]
        aliases = e.setdefault("source_aliases", [
            {"source": e.get("source"), "license": e.get("license"),
             "upstream_lineage": list(e.get("upstream_lineage") or [])}])
        cand = {"source": source, "license": license,
                "upstream_lineage": list(upstream_lineage)}
        if cand in aliases:
            return False
        aliases.append(cand)
        return True

    def sources_of(self, gh: str) -> list:
        """Every provenance recorded for one geometry."""
        if gh not in self.entries:
            raise ValueError(f"unknown geometry_hash {gh!r}")
        e = self.entries[gh]
        return list(e.get("source_aliases") or
                    [{"source": e.get("source"), "license": e.get("license"),
                      "upstream_lineage": list(e.get("upstream_lineage") or [])}])

    # ---- variant / overlay / lineage -------------------------------------

    def add_variant(self, gh: str, *, source: str = "", **attrs) -> str:
        """Record a texture/scale/pose/lighting variant of a shape we already own.

        Raises when the shape is unknown: a variant of nothing is a new asset,
        and letting it through here would create a variant table whose parents
        do not exist -- unresolvable later, and it looks like data.
        """
        if gh not in self.entries:
            raise ValueError(
                f"variant of unknown geometry_hash {gh!r}: a variant attaches to a "
                f"shape already in the registry. Call add() first, or this is a "
                f"new asset rather than a variant.")
        vk = variant_key(gh, **attrs)
        self.entries[gh].setdefault("variants", {})
        self.entries[gh]["variants"].setdefault(
            vk, {"source": source, **{k: _norm(v) for k, v in attrs.items()}})
        return vk

    def add_overlay(self, scene: str, *, source: str = "", **attrs) -> str:
        """Record a language/task/reward/seed/camera overlay on a scene.

        Overlays live beside the assets rather than inside one, because a scene
        is not a geometry_hash. `CONTEXT.md`: 一个"新任务"通常只是 overlay.
        """
        if scene not in self.scenes:
            raise ValueError(
                f"overlay on unregistered scene {scene!r}: an overlay is a "
                f"dressing OF a scene, so the scene has to exist first. Call "
                f"register_scene(). The previous version used setdefault and "
                f"created the scene silently, which meant a typo'd or "
                f"mis-computed scene_key produced a brand-new scene that looked "
                f"exactly like a real one.")
        ok = overlay_key(scene, **attrs)
        self.overlays.setdefault(scene, {})
        self.overlays[scene].setdefault(
            ok, {"source": source, **{k: _norm(v) for k, v in attrs.items()}})
        return ok

    def register_scene(self, fixture_names, fixture_positions=None, *,
                       source: str = "", **extra) -> str:
        """Declare a room layout. Returns its scene_key.

        Idempotent: the same layout re-registered returns the same key and does
        not duplicate. A DIFFERENT layout is a different scene by construction --
        `scene_key` is computed from the fixtures, so this cannot be fooled by a
        caller who thinks two layouts are 'basically the same'.
        """
        sk = scene_key(fixture_names, fixture_positions)
        rec = self.scenes.setdefault(sk, {
            "fixtures": sorted(str(n) for n in fixture_names),
            "source": source, **extra})
        if source and rec.get("source") != source:
            rec.setdefault("source_aliases", []).append(source)
        return sk

    def add_appearance(self, base_key: str, kind: str, *, source: str = "",
                       artifact_sha256: str = "", **extra) -> str:
        """Record an appearance artifact ATTACHED to an existing base.

        Never touches `self.entries`. See the APPEARANCE_* block above for what
        that does and does not guarantee.
        """
        if kind not in APPEARANCE_KINDS:
            raise ValueError(
                f"unknown appearance kind {kind!r}; known: {list(APPEARANCE_KINDS)}")
        known = base_key in self.entries or base_key in self.scenes
        if not known:
            raise ValueError(
                f"appearance {kind!r} attached to unknown base {base_key!r}: an "
                f"appearance layer re-skins something that already exists. It is "
                f"NOT a geometry root -- this pipeline is MuJoCo-authoritative "
                f"and every physical verdict comes from a mesh (CONTEXT.md "
                f"视觉域). Register the mesh or the scene first.")
        ak = _appearance_key(base_key, kind, artifact_sha256, extra)
        self.appearance.setdefault(ak, {
            "base_key": base_key, "kind": kind, "source": source,
            "artifact_sha256": artifact_sha256,
            "base_is_geometry": base_key in self.entries, **extra})
        return ak

    def register_appearance_manifest(
        self,
        manifest: AppearanceAssetManifest,
        *,
        resolve_artifact,
    ) -> str:
        """Verify and attach one typed appearance manifest to exactly one base.

        ``add_appearance`` stays as the compatibility-level primitive. New
        compilers use this seam so artifact bytes, the complete manifest digest,
        and the geometry/scene namespace decision travel together.
        """
        if not isinstance(manifest, AppearanceAssetManifest):
            raise TypeError("manifest must be an AppearanceAssetManifest")
        self._appearance_base_is_geometry(manifest.base_key)
        manifest.verify_artifact(resolve_artifact)
        appearance_key = self.add_appearance(
            manifest.base_key,
            manifest.kind,
            source=manifest.source,
            artifact_sha256=manifest.artifact_sha256,
            manifest=manifest.to_dict(),
            manifest_sha256=manifest.content_sha256(),
        )
        self.assert_no_appearance_in_geometry()
        try:
            stored_manifest = self.get_appearance_manifest(appearance_key)
        except ValueError as exc:
            raise ValueError(
                f"appearance key {appearance_key!r} does not contain the requested manifest"
            ) from exc
        if stored_manifest != manifest:
            raise ValueError(
                f"appearance key {appearance_key!r} does not contain the requested manifest"
            )
        return appearance_key

    def _appearance_base_is_geometry(self, base_key: str) -> bool:
        """Require one current base namespace and return its authoritative type."""
        is_geometry = base_key in self.entries
        is_scene = base_key in self.scenes
        if not is_geometry and not is_scene:
            raise ValueError(f"appearance manifest attached to unknown base {base_key!r}")
        if is_geometry and is_scene:
            raise ValueError(
                f"appearance manifest base {base_key!r} is ambiguous: "
                "it exists in both geometry and scene namespaces"
            )
        return is_geometry

    def get_appearance_manifest(self, appearance_key: str) -> AppearanceAssetManifest:
        """Reconstruct and re-validate a typed manifest stored in ``__appearance__``."""
        record = self.appearance.get(appearance_key)
        if record is None:
            raise ValueError(f"unknown appearance key {appearance_key!r}")
        payload = record.get("manifest")
        recorded_digest = record.get("manifest_sha256")
        if not isinstance(payload, Mapping) or not isinstance(recorded_digest, str):
            raise ValueError(
                f"appearance {appearance_key!r} is INCOMPLETE: no typed manifest/digest"
            )
        manifest = AppearanceAssetManifest.from_dict(payload)
        observed_digest = manifest.content_sha256()
        if recorded_digest != observed_digest:
            raise ValueError(
                f"appearance {appearance_key!r} manifest_sha256 mismatch: "
                f"recorded={recorded_digest}, observed={observed_digest}"
            )
        expected_key = _appearance_key(
            manifest.base_key,
            manifest.kind,
            manifest.artifact_sha256,
            {"manifest": manifest.to_dict(), "manifest_sha256": observed_digest},
        )
        if appearance_key != expected_key:
            raise ValueError(
                f"appearance key/content mismatch: stored={appearance_key!r}, "
                f"expected={expected_key!r}"
            )
        is_geometry = self._appearance_base_is_geometry(manifest.base_key)
        if record.get("base_is_geometry") is not is_geometry:
            raise ValueError(
                f"appearance {appearance_key!r} base_is_geometry disagrees with "
                f"the current registry namespace for {manifest.base_key!r}"
            )
        for name in ("base_key", "kind", "source", "artifact_sha256"):
            if record.get(name) != getattr(manifest, name):
                raise ValueError(
                    f"appearance {appearance_key!r} typed manifest disagrees with "
                    f"registry field {name!r}"
                )
        return manifest

    def appearances_of(self, base_key: str) -> dict:
        return {k: v for k, v in self.appearance.items()
                if v.get("base_key") == base_key}

    def assert_no_appearance_in_geometry(self) -> None:
        """Auditable invariant: nothing in the geometry table is an appearance record.

        Cheap enough to run after every ingest. It is the check that would have
        caught a splat pipeline reaching for `add()`.
        """
        bad = [gh for gh, e in self.entries.items()
               if _is_appearance_key(gh)
               or str(e.get("source", "")).lower() in APPEARANCE_SOURCES
               or any(str(x).lower() in APPEARANCE_SOURCES
                      for x in (e.get("upstream_lineage") or []))]
        if bad:
            raise ValueError(
                f"appearance artifacts found in the GEOMETRY table: {bad[:5]}. "
                f"Geometric lineage is contaminated -- every dedup and every "
                f"physical verdict downstream is now reading a look-alike as a mesh.")

    def lineage_chain(self, gh: str, _seen=None) -> list:
        """Walk `derived_from` back to the root asset, refusing cycles.

        A CoACD decomposition, a watertight repair and a decimation are all
        derived (`CONTEXT.md`), so this is how one asks "what shape is this
        really" without trusting the name it was stored under.
        """
        _seen = _seen or []
        if gh in _seen:
            raise ValueError(f"derived_from cycle: {_seen + [gh]}")
        if gh not in self.entries:
            raise ValueError(f"lineage broken: {gh!r} is not in the registry")
        chain = _seen + [gh]
        parent = self.entries[gh].get("derived_from")
        if not parent:
            return chain
        return self.lineage_chain(parent, chain)

    def variants_of(self, gh: str) -> dict:
        if gh not in self.entries:
            raise ValueError(f"unknown geometry_hash {gh!r}")
        return dict(self.entries[gh].get("variants", {}))

    def accept_if_new(self, gh: str, **kw):
        """The P1 rule '只接收几何 hash 未命中的' as one call.

        Returns (accepted: bool, entry). A hit is NOT an error -- it is the rule
        working -- but the caller has to be told which happened, because
        "recorded a new asset" and "recognised one we own" have different
        downstream consequences and the old `add()` returned the same thing for
        both.
        """
        hit = gh in self.entries
        entry = self.add(gh, **kw)
        return (not hit), entry

    def find_similar(self, descriptor, n_vertices: int = 0, tol: float = None):
        """Tolerant lookup. Returns (gh, entry, verdict) or None.

        `verdict` is one of SAME / UNCERTAIN, never a bare boolean -- see
        `classify_match`. UNCERTAIN hits are RETURNED rather than dropped,
        because the caller is the one who can look at the mesh; swallowing them
        here would silently re-import geometry we already own.

        Entries only carry a descriptor if `add` was given one, so this returns
        None for anything recorded by hash alone rather than pretending to know.
        """
        d = np.asarray(descriptor, dtype=np.float64)
        best, best_dist = None, float("inf")
        for gh, e in self.entries.items():
            if "descriptor" not in e:
                continue
            dist = float(np.abs(np.asarray(e["descriptor"]) - d).max())
            if dist < best_dist:
                best, best_dist = (gh, e), dist
        if best is None:
            return None
        if tol is not None:
            return (*best, "SAME") if best_dist <= tol else None
        n_other = int(best[1].get("n_vertices", 0)) or n_vertices
        if not n_vertices and not n_other:
            raise ValueError(
                "find_similar needs n_vertices (or entries carrying it): the "
                "tolerance depends on mesh resolution -- a flat one merged two "
                "distinct LIBERO mugs.")
        verdict = classify_match(best_dist, n_vertices or n_other, n_other or n_vertices)
        return (*best, verdict) if verdict in ("SAME", "UNCERTAIN") else None

    def save(self) -> None:
        payload = dict(self.entries)
        if self.overlays:
            payload["__overlays__"] = self.overlays
        if self.scenes:
            payload["__scenes__"] = self.scenes
        if self.appearance:
            payload["__appearance__"] = self.appearance
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        os.replace(tmp, self.path)


def measure_discrimination(mesh_paths: list) -> dict:
    """Observed false-merge rate over a real mesh library.

    The fingerprint's usefulness is an empirical property, not a design claim.
    Distinct files that are genuinely distinct objects must not collide; the same
    object re-exported, rescaled or reposed must. Run this before trusting the
    key on a new asset family -- especially before changing `QUANT` or
    `RADIAL_BINS`.
    """
    by_hash: Dict[str, list] = {}
    failed = []
    for p in mesh_paths:
        try:
            by_hash.setdefault(geometry_hash(p), []).append(p)
        except Exception as exc:                                  # noqa: BLE001
            failed.append((p, f"{type(exc).__name__}: {exc}"))
    # A collision is not automatically a false merge, and the first version of
    # this function conflated the two -- it reported "19 colliding" on LIBERO
    # where most were CORRECT: `drawer_high/low/middle` really are one mesh at
    # three heights, which `CONTEXT.md` calls a variant. Counting collisions
    # answers the wrong question.
    correct, suspect = {}, {}
    for h, ps in by_hash.items():
        if len(ps) < 2:
            continue
        digests = {hashlib.sha256(open(x, "rb").read()).hexdigest() for x in ps}
        names = {os.path.basename(x) for x in ps}
        if len(digests) == 1 or len(names) == 1:
            # byte-identical, or the same asset re-exported: merging is right
            correct[h] = ps
        else:
            suspect[h] = ps
    return {
        "meshes": len(mesh_paths),
        "unreadable": len(failed),
        "distinct_hashes": len(by_hash),
        "merged_correctly": len(correct),
        "needs_inspection": len(suspect),
        "suspect_groups": {h: sorted(os.path.basename(x) for x in ps)
                           for h, ps in list(suspect.items())[:12]},
        "failures": failed[:5],
    }


def audit_local_mesh_library(mesh_paths: Sequence[str]) -> dict:
    """Audit actual local visual meshes without miscounting collision parts.

    ``*_col`` files are counted but deliberately not sent through the visual
    geometry matcher.  They cannot be assigned a collision_hash until the MJCF
    groups the parts into one collision scheme; treating every part as an object
    would recreate the geometry/collision namespace bug at the statistics layer.
    """
    paths = sorted(str(path) for path in mesh_paths)
    collision_parts = [
        path for path in paths
        if os.path.splitext(os.path.basename(path))[0].endswith("_col")
    ]
    visual = [path for path in paths if path not in collision_parts]
    return {
        "input_mesh_files": len(paths),
        "visual_mesh_files": len(visual),
        "collision_part_files": len(collision_parts),
        "visual_geometry_measurement": measure_discrimination(visual),
        "collision_coverage": (
            "COUNT_ONLY: collision parts were not grouped by MJCF, so no "
            "collision_hash or collision-family count is claimed."),
    }


def load_identity_claims(path: str) -> list[Mapping[str, Any]]:
    """Load the executable cross-source fixture format, fail closed."""
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load identity claims {path}: {exc}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ValueError(f"{path}: identity claims schema_version must be 1")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path}: records must contain at least one identity claim")
    if not all(isinstance(record, Mapping) for record in records):
        raise ValueError(f"{path}: every records[] item must be an object")
    return records


def audit_identity_records(records: Sequence[Mapping[str, Any]],
                           ledger: IdentityLedger) -> dict:
    """Resolve a sequence and report reduction without calling it mesh coverage.

    ``input_records`` is a metadata/fixture count.  It is intentionally not
    labelled "assets before" because variants, overlays and refused requests are
    not assets.  Geometry coverage is only the number of records that actually
    carry hashes through the OBJECT seam.
    """
    before = ledger.summary()
    verdicts = []
    expectation_mismatches = []
    kind_counts: Dict[str, int] = {}
    for record in records:
        kind = str(record.get("kind") or "<missing>").upper()
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        verdict = ledger.resolve(record)
        item = {
            "record_id": verdict.record_id,
            "kind": kind,
            "status": verdict.status,
            "family_key": verdict.family_key,
            "merged_with": verdict.merged_with,
            "reason": verdict.reason,
        }
        expected = record.get("expected_status")
        if expected is not None:
            item["expected_status"] = expected
            if verdict.status != expected:
                expectation_mismatches.append({
                    "record_id": verdict.record_id,
                    "expected": expected,
                    "actual": verdict.status,
                })
        verdicts.append(item)
    summary = ledger.summary()
    numeric_keys = (
        "records", "geometry_families", "object_ids", "collision_families",
        "derived_artifacts", "scene_families", "robot_families", "variants",
        "overlays",
    )
    delta = {key: summary[key] - before[key] for key in numeric_keys}
    delta["status_counts"] = {
        status: summary["status_counts"][status] - before["status_counts"][status]
        for status in sorted(IDENTITY_STATUSES)
    }
    object_verdicts = [item for item in verdicts if item["kind"] == "OBJECT"]
    benchmark_labels = {
        str(record.get("benchmark")) for record in records
        if str(record.get("kind") or "").upper() == "OBJECT"
        and record.get("benchmark")
    }
    dedup_statistics = {
        "object_records_before": len(object_verdicts),
        "benchmark_labels_on_object_records": len(benchmark_labels),
        "geometry_families_after": delta["geometry_families"],
        "object_same_family_merges": sum(
            item["status"] == SAME_FAMILY for item in object_verdicts),
        "object_distinct_candidates": sum(
            item["status"] == DISTINCT for item in object_verdicts),
        "object_refused": sum(item["status"] == REFUSED for item in object_verdicts),
        "object_incomplete": sum(
            item["status"] in {INCOMPLETE, ERROR} for item in object_verdicts),
        "warning": (
            "benchmark_labels_on_object_records is a counterfactual naive count, "
            "not an asset-family count"),
    }
    return {
        "schema_version": 1,
        "input_records": len(records),
        "input_kind_counts": dict(sorted(kind_counts.items())),
        "ledger_before": before,
        "ledger_delta": delta,
        "ledger_summary": summary,
        "dedup_statistics": dedup_statistics,
        "expectation_mismatches": expectation_mismatches,
        "verdicts": verdicts,
        "coverage_boundary": (
            "Identity metadata/fixture audit only. It is not full-mesh dedup for "
            "any undownloaded upstream dataset, and DISTINCT is not asset-gate PASS."),
    }


def source_catalog_identity_records(paths: Sequence[str]) -> tuple[list[dict], list[dict]]:
    """Translate shipped source components into identity requests.

    The translation is conservative: a ROOT without downloaded bytes has no
    geometry_hash and a SCENE config has no scene_key, so both remain INCOMPLETE.
    DATA and APPEARANCE components become metadata-only OVERLAY records and can
    never mint geometry or a reusable real-world scene.
    """
    from source_catalog import load_catalog, validate_catalog

    records: list[dict] = []
    catalog_verdicts: list[dict] = []
    for path in paths:
        payload = load_catalog(path)
        catalog_verdict = validate_catalog(payload)
        catalog_verdicts.append({
            "path": str(path),
            "catalog": catalog_verdict.catalog,
            "status": catalog_verdict.status,
            "structurally_valid": catalog_verdict.ok,
            "status_counts": dict(catalog_verdict.status_counts),
        })
        for source in payload.get("sources", []):
            source_id = str(source.get("source_id") or "<source>")
            for component in source.get("components", []):
                layer = str(component.get("layer") or "").upper()
                name = str(component.get("name") or "<component>")
                common = {
                    "record_id": f"catalog:{payload.get('catalog')}:{source_id}:{name}",
                    "source": source_id,
                    "benchmark": source_id,
                    "declared_status": component.get("status", "INCOMPLETE"),
                    "catalog_layer": layer,
                }
                if layer == "ROOT":
                    claim = {**common, "kind": "OBJECT"}
                elif layer == "SCENE":
                    claim = {**common, "kind": "SCENE"}
                elif layer == "VARIANT":
                    claim = {
                        **common, "kind": "VARIANT", "metadata_only": True,
                        "base": component.get("base"),
                    }
                else:
                    # OVERLAY, APPEARANCE and DATA are all non-lineage metadata at
                    # this seam. Their original layer remains explicit above.
                    claim = {
                        **common, "kind": "OVERLAY", "metadata_only": True,
                        "base": (component.get("base") or
                                 ">".join(component.get("geometry_lineage") or []) or
                                 source_id),
                    }
                records.append(claim)
    return records, catalog_verdicts


def audit_source_catalog_identity(paths: Sequence[str], ledger: IdentityLedger) -> dict:
    records, catalog_verdicts = source_catalog_identity_records(paths)
    audit = audit_identity_records(records, ledger)
    audit["catalog_verdicts"] = catalog_verdicts
    audit["catalog_component_records"] = len(records)
    audit["catalog_scope"] = (
        "Existing OVERLAY/DATA JSON metadata only; no upstream archives or meshes "
        "were downloaded for this audit.")
    return audit


if __name__ == "__main__":
    import argparse
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", metavar="GLOB",
                    help="measure discrimination over a mesh glob")
    ap.add_argument("--mesh-audit", metavar="GLOB",
                    help="audit local visual meshes while separating *_col parts")
    ap.add_argument("--mjcf-collision-audit", metavar="GLOB",
                    help="compile MJCFs and hash complete collision schemes")
    ap.add_argument("--loose-collision-parts", metavar="GLOB",
                    help="inventory loose *_col files against the MJCF audit")
    ap.add_argument("--identity-claims", metavar="JSON",
                    help="resolve executable cross-source identity claims")
    ap.add_argument("--source-catalog", action="append", default=[], metavar="JSON",
                    help="audit an OVERLAY/DATA source catalog (repeatable)")
    ap.add_argument("--identity-ledger", metavar="JSON",
                    help="persistent identity ledger path")
    ap.add_argument("--audit-output", metavar="JSON",
                    help="write the complete audit report atomically")
    a = ap.parse_args()
    reports = {}
    if a.measure:
        paths = sorted(glob.glob(a.measure, recursive=True))
        print(json.dumps(measure_discrimination(paths), indent=2))
    if a.mesh_audit:
        reports["local_mesh_library"] = audit_local_mesh_library(
            sorted(glob.glob(a.mesh_audit, recursive=True)))
    if a.mjcf_collision_audit:
        reports["mjcf_collision_library"] = audit_mjcf_collision_library(
            sorted(glob.glob(a.mjcf_collision_audit, recursive=True)),
            loose_collision_parts=sorted(glob.glob(
                a.loose_collision_parts or "/__no_loose_collision_parts__",
                recursive=True,
            )),
        )
    if a.identity_claims or a.source_catalog:
        if not a.identity_ledger:
            ap.error("--identity-ledger is required for identity audits")
        ledger = IdentityLedger(a.identity_ledger)
        if a.identity_claims:
            reports["cross_source"] = audit_identity_records(
                load_identity_claims(a.identity_claims), ledger)
        if a.source_catalog:
            reports["source_catalogs"] = audit_source_catalog_identity(
                a.source_catalog, ledger)
        mismatches = sum(
            len(report.get("expectation_mismatches", []))
            for report in reports.values())
        if mismatches:
            raise SystemExit(3)
    if reports:
        if a.audit_output:
            os.makedirs(os.path.dirname(os.path.abspath(a.audit_output)), exist_ok=True)
            tmp = a.audit_output + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(reports, fh, indent=2, sort_keys=True, ensure_ascii=False)
            os.replace(tmp, a.audit_output)
        print(json.dumps(reports, indent=2, sort_keys=True, ensure_ascii=False))
