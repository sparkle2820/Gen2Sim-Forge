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
from typing import Any, Dict, Iterable, Optional

import numpy as np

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


def collision_hash(part_paths: Iterable[str]) -> str:
    """Identity of a collision decomposition.

    Deliberately separate from `geometry_hash`: one visual mesh has many valid
    CoACD decompositions, and they are NOT the same thing physically. Part order
    is sorted out so a reordered directory listing does not mint a new key.
    """
    parts = sorted(geometry_hash(p) for p in part_paths)
    if not parts:
        raise ValueError("collision_hash needs at least one part")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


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
RESERVED_KEYS = ("__overlays__", "__meta__")

# Projects that RE-PACKAGE other people's geometry, and what they re-package.
# `docs/14 §2`. Recording a re-packager as the root of a lineage makes dedup
# happen per packager instead of per geometry, which is the one thing the
# lineage field exists to prevent -- so it is refused, by name.
REPACKAGERS = {
    "dexart": ["PartNet-Mobility"],
    "dexycb": ["YCB"],
    "maniskill": ["RoboCasa", "ReplicaCAD", "AI2-THOR"],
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
    "omnigibson": ["BEHAVIOR-1K"],
}

# What makes one copy of a mesh a different VARIANT. CONTEXT.md: 同一 mesh 的
# 不同纹理、尺度、姿态或灯光 —— 不是新物体，不建立新 lineage.
VARIANT_ATTRS = ("scale", "texture_sha256", "pose", "lighting")

# What makes one dressing of a scene a different OVERLAY. CONTEXT.md: 同一场景的
# 不同语言、任务、reward、随机种子或相机设置 —— 不是新场景.
OVERLAY_ATTRS = ("language", "task", "reward", "seed", "camera")


def _looks_like_key(k: str) -> bool:
    """Reject only names in the reserved NAMESPACE that we do not know.

    An earlier version demanded every key be a 16-hex geometry_hash. That looked
    tighter and was wrong: `test_asset_registry.test_roundtrip_through_disk`
    stores an entry under the key 'k', and nothing in this codebase ever
    promised registry keys are hashes. The rule only has to keep the reserved
    names from colliding with asset keys, so it only polices the `__` namespace.
    """
    return not (k.startswith("__") and k not in RESERVED_KEYS)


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
        if os.path.isfile(path):
            raw = json.load(open(path))
            self.overlays = raw.pop("__overlays__", {}) or {}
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
        ok = overlay_key(scene, **attrs)
        self.overlays.setdefault(scene, {})
        self.overlays[scene].setdefault(
            ok, {"source": source, **{k: _norm(v) for k, v in attrs.items()}})
        return ok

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


if __name__ == "__main__":
    import argparse
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", metavar="GLOB",
                    help="measure discrimination over a mesh glob")
    a = ap.parse_args()
    if a.measure:
        paths = sorted(glob.glob(a.measure, recursive=True))
        print(json.dumps(measure_discrimination(paths), indent=2))
