#!/usr/bin/env python3
"""The declaration site for what "this external source is ingested" MEANS.

`contracts.py` says what a RELEASE is. This says what an ASSET SOURCE is, and it
exists for the same reason: the condition was already being enforced, in pieces,
at whichever call site happened to need a piece of it.

    docs/13 §2.2   robosuite's `can.xml` has one mesh geom doing visual AND
                   collision duty, so MuJoCo silently takes its convex hull.
                   Nothing anywhere recorded "this asset's collision geometry is
                   an implicit hull" -- it was a property of the loader.
    docs/05        `white_yellow_mug`'s 10 microwave geoms carried a nonzero
                   `margin`, which MJWarp's MULTICCD/NATIVECCD path rejects. The
                   margin was in the XML; nothing declared that it was there.
    docs/14 §4③    menagerie ships collision geometry and no README says how it
                   was made or whether it was ever checked against hardware.
                   "It has collision geometry" and "its collision geometry is
                   usable" are different claims and were being written as one.

Every one is the same shape as the three failures `contracts.py` was built for:
**part of a contract living only inside one caller, or inside a loader default.**

## 充要条件 — what makes a source ingested

A source is ingested when, for every asset it claims, all eight of these hold.
Not seven. `assert_ingested()` is the executable form of this list and it
raises, naming which clause failed.

    1. SourceRef        which upstream, at which BYTES (archive sha256), under
                        which ASSET licence -- separately from the code licence
    2. UnitsFrame       source units, up axis, handedness, and the transform to
                        MuJoCo's frame, declared as numbers and cross-checked
    3. mjcf             an MJCF exists, MuJoCo compiles it, and we hold its
                        content hash
    4. CollisionProvenance   where the collision geometry came from -- including
                        the case where it came from a loader default
    5. PhysicsProvenance     mass and friction with their SOURCES named;
                        "assumed" is a legal value, silence is not
    6. RenderAvailability    both renderers, plus UV coverage, plus a render gap
                        that is only meaningful next to a noise floor
    7. LiberoInterfaceBinding   the correspondence to LIBERO, the canonical
                        baseline and interface standard for this pipeline
    8. eight gate PASSes (see `asset_gates.py`)

## Two rules carried over from `contracts.py`, because they were paid for twice

- **References are by content hash, never by path.** An upstream archive is
  re-cut in place more often than a path changes. `archive_sha256` is the
  identity of the bytes we actually read.
- **A field that can be silent must be required.** Every `*_source` field below
  is mandatory and has an explicit "assumed"/"loader_default" value, because
  the failure mode is never a wrong value -- it is no value at all, wearing a
  plausible default.

## These raise.

`CONTEXT.md`: a check that prints a number and continues is not a gate. Nothing
in this module warns.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = 1

# A GateResult is only meaningful together with the exact suite that produced
# it.  Bump the version and replace the semantic hash whenever the executable
# gate semantics change.  `asset_gates.assert_gate_suite_frozen()` proves the
# hash against the module AST at import time; these keys make the proof travel
# with every persisted verdict.
# v3 (2026-09-17): hash scheme canonical-ast-v1 (pipeline/assets/gate_suite_hash.py),
# identical on Python 3.10 and 3.13.  Gate semantics are unchanged since v1.
GATE_SUITE_VERSION = 3
GATE_SUITE_SEMANTIC_SHA256 = "78867a9669f87b86be9fdbc760ac2dd4fe8ce8849c2228a5b3619d0bf128ef57"
# Stamps written by the old ast.dump-based hash for the SAME gate AST as v3:
# v1 was computed on Python 3.10, v2 on Python 3.13.  Evidence:
# results/horizontal/h0y-*/ (canonical AST identical at b1a490d..HEAD).
# Empty this set when gate semantics next change.
GATE_SUITE_EQUIVALENT_STAMPS = frozenset({
    (1, "6a41800f1d4c6c379ee5ebcbc576622f9c89d216b665a483d982199c7a2e1f46"),
    (2, "969d14a357f2cbac744a39c57fea6a715751203b2d8f6def54cfb1315b58ff79"),
})
GATE_SUITE_VERSION_KEY = "_gate_suite_version"
GATE_SUITE_SEMANTIC_SHA256_KEY = "_gate_suite_semantic_sha256"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------
# the target frame, named once
# --------------------------------------------------------------------------

# MuJoCo's world: metres, Z up, right-handed. Written down because every
# conversion in this module is "source -> this", and an implicit target is how
# a Y-up source gets ingested with a Z-up label.
TARGET_LENGTH_UNIT = "m"
TARGET_UP_AXIS = "z"
TARGET_HANDEDNESS = "right"

# Length units we will convert from, and the ONLY factors that pair with them.
# `scale_to_meters` is checked against this table rather than trusted, because
# "declared mm, scale 1.0" is a single-character mistake that produces a model
# that compiles, renders, and is 1000x too big.
UNIT_TO_METERS = {"m": 1.0, "dm": 0.1, "cm": 0.01, "mm": 0.001, "in": 0.0254}


# --------------------------------------------------------------------------
# 1. source identity
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRef:
    """Which upstream, at which bytes, under which ASSET licence.

    `license_scope` exists because of `docs/13`'s headline finding: five of the
    seven first-tier sources licence their CODE and their ASSETS differently,
    and "X is MIT" without saying which half is not a statement. LIBERO is the
    limiting case -- MIT code, and an asset licence the authors' own NeurIPS
    checklist marks `[N/A]`.

    `CONTEXT.md` separates 声明缺失 from 许可未知 and so does this: `UNDECLARED`
    means upstream never said, and no amount of further research clears it, so
    it may not be paired with `redistributable=True`. `UNKNOWN` means we have
    not looked, and it is refused outright -- recording "we have not looked" as
    if it were a finding is how the two got conflated in the first place.
    """
    source: str
    upstream_lineage: List[str]      # ROOT first: ["YCB"], ["ShapeNet", "PartNet", "PartNet-Mobility"]
    license_code: str                # licence of the ASSETS under license_scope
    license_scope: str               # "assets" | "assets_and_code"
    redistributable: bool
    upstream_url: str
    archive_sha256: str
    retrieved_utc: str

    def __post_init__(self):
        if not self.source:
            raise ValueError("source must be named")
        if not self.upstream_lineage:
            raise ValueError(
                f"{self.source}: upstream_lineage is required and must start at the "
                f"ROOT. Re-packagers (ManiSkill, BEHAVIOR, OmniGibson, DexYCB) that "
                f"record themselves dedup per packager instead of per geometry.")
        if self.license_scope not in ("assets", "assets_and_code"):
            raise ValueError(
                f"{self.source}: license_scope must say the licence covers the "
                f"ASSETS; got {self.license_scope!r}. A code licence quoted as an "
                f"asset licence is docs/13 §2.1 -- LIBERO's MIT covers the code and "
                f"says nothing about the 17 TurboSquid meshes.")
        if self.license_code == "UNKNOWN":
            raise ValueError(
                f"{self.source}: license_code 'UNKNOWN' means nobody looked. Look, "
                f"then record what upstream says -- 'UNDECLARED' if it says nothing.")
        if self.redistributable and self.license_code in ("UNDECLARED", "UNKNOWN"):
            raise ValueError(
                f"{self.source}: redistributable=True with license_code "
                f"{self.license_code!r}. An undeclared asset licence cannot be "
                f"cleared by research (CONTEXT.md 声明缺失 vs 许可未知); it needs a "
                f"statement from upstream or a rebuild from another source.")
        if not _HEX64.match(self.archive_sha256 or ""):
            raise ValueError(
                f"{self.source}: archive_sha256 must be a 64-hex content hash of the "
                f"archive we actually read. A URL is not an identity -- upstream "
                f"archives get re-cut in place.")


# --------------------------------------------------------------------------
# 2. units and coordinate frame
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class UnitsFrame:
    """Source units and axes, and the exact transform to MuJoCo's frame.

    Declared as NUMBERS, not as a sentence. `docs/15` records what a prose spec
    field costs: `image_orientation: "policy-facing (mjwarp raw + hflip)"` reads
    correctly, cannot be validated, and the failure it described was a call site
    that skipped the flip.

    ⚠ `axis_sign` is checked for handedness. A single negative sign mirrors the
    geometry: the model compiles, renders plausibly, and every chirality in the
    scene is wrong -- a mug's handle ends up on the other side and no gate that
    measures sizes will notice.
    """
    source_length_unit: str
    source_up_axis: str              # "x" | "y" | "z"
    source_handedness: str           # "right" | "left"
    scale_to_meters: float
    axis_permutation: Tuple[int, int, int]
    axis_sign: Tuple[float, float, float]
    origin_convention: str           # "mesh_origin" | "aabb_center" | "resting_contact"

    def __post_init__(self):
        if self.source_length_unit not in UNIT_TO_METERS:
            raise ValueError(
                f"unknown source_length_unit {self.source_length_unit!r}; "
                f"known: {sorted(UNIT_TO_METERS)}")
        want = UNIT_TO_METERS[self.source_length_unit]
        if abs(self.scale_to_meters - want) > 1e-12 * max(1.0, want):
            raise ValueError(
                f"scale_to_meters={self.scale_to_meters} contradicts "
                f"source_length_unit={self.source_length_unit!r} (would be {want}). "
                f"Declaring mm and scaling by 1.0 compiles and renders fine at "
                f"1000x size.")
        if sorted(self.axis_permutation) != [0, 1, 2]:
            raise ValueError(
                f"axis_permutation must be a permutation of (0,1,2); got "
                f"{self.axis_permutation}")
        if any(abs(abs(s) - 1.0) > 1e-12 for s in self.axis_sign):
            raise ValueError(
                f"axis_sign entries must be +1 or -1; got {self.axis_sign}. Scale "
                f"belongs in scale_to_meters -- folding it into the sign hides it "
                f"from the unit check above.")
        det = self.axis_sign[0] * self.axis_sign[1] * self.axis_sign[2]
        # A permutation's determinant is its parity; combined with the signs this
        # is the determinant of the whole linear map.
        p = self.axis_permutation
        parity = 1.0
        seen = list(p)
        for i in range(3):
            for j in range(i + 1, 3):
                if seen[i] > seen[j]:
                    parity = -parity
        handed_in = 1.0 if self.source_handedness == "right" else -1.0
        if handed_in * parity * det <= 0.0:
            raise ValueError(
                f"axis_permutation={p} axis_sign={self.axis_sign} on a "
                f"{self.source_handedness}-handed source MIRRORS the geometry "
                f"(det<0). MuJoCo's frame is {TARGET_HANDEDNESS}-handed; a mirrored "
                f"asset compiles, renders, and is chirally wrong everywhere.")
        if self.origin_convention not in ("mesh_origin", "aabb_center", "resting_contact"):
            raise ValueError(f"unknown origin_convention {self.origin_convention!r}")

    def target_up_axis(self) -> str:
        """Where the source's up axis lands. Must be `z` after conversion."""
        src = {"x": 0, "y": 1, "z": 2}[self.source_up_axis]
        # axis_permutation[i] = which SOURCE axis feeds target axis i
        for tgt, s in enumerate(self.axis_permutation):
            if s == src:
                return "xyz"[tgt]
        raise AssertionError("unreachable: permutation checked in __post_init__")


# --------------------------------------------------------------------------
# 3. collision provenance
# --------------------------------------------------------------------------

# `mujoco_convex_hull_of_visual` is in this list on purpose. robosuite's objects
# have no separate collision geometry at all; MuJoCo takes the convex hull of
# the visual mesh and nothing says so out loud (docs/13 §2.2). Ingesting such an
# asset is allowed -- pretending it has a decomposition is not.
COLLISION_METHODS = (
    "coacd",
    "upstream_convex_decomposition",
    "upstream_primitives",
    "mujoco_convex_hull_of_visual",
)


@dataclass(frozen=True)
class CollisionProvenance:
    """Where the collision geometry came from, INCLUDING when it came from a default.

    `derived_from` is mandatory and holds the visual mesh's `geometry_hash`.
    `CONTEXT.md`: CoACD decompositions, watertight repairs and decimations are
    派生资产 -- they attach to an existing lineage instead of starting one.
    """
    method: str
    collision_hash: str              # asset_registry.collision_hash over the parts
    part_count: int
    derived_from: str                # geometry_hash of the visual mesh
    params_sha256: Optional[str] = None
    upstream_verified_against_hardware: bool = False

    def __post_init__(self):
        if self.method not in COLLISION_METHODS:
            raise ValueError(
                f"unknown collision method {self.method!r}; known: {COLLISION_METHODS}")
        if self.part_count < 1:
            raise ValueError("part_count must be >= 1")
        if not self.derived_from:
            raise ValueError(
                "derived_from must carry the visual mesh's geometry_hash: a "
                "decomposition is a derived asset and does not open a lineage")
        if self.method == "coacd" and not self.params_sha256:
            raise ValueError(
                "method='coacd' requires params_sha256. docs/06 measured CoACD's "
                "run-to-run noise floor at +-1.2% parts / +-1.1% Hausdorff, so two "
                "runs of 'the same' decomposition are not the same artifact unless "
                "the parameters are pinned.")
        if self.method == "mujoco_convex_hull_of_visual" and self.part_count != 1:
            raise ValueError(
                "a MuJoCo implicit convex hull is exactly one part; part_count "
                f"{self.part_count} claims a decomposition that does not exist")
        if self.method.startswith("upstream") and self.upstream_verified_against_hardware:
            # allowed, but it must be a claim someone can check
            pass


# --------------------------------------------------------------------------
# 4. physics provenance
# --------------------------------------------------------------------------

MASS_SOURCES = ("upstream_measured", "upstream_declared", "density_assumed")
FRICTION_SOURCES = ("upstream_declared", "libero_convention", "assumed",
                    "mujoco_loader_default")
INERTIA_SOURCES = ("mujoco_compiled", "upstream_declared")

# MuJoCo's compiled-in default when a geom declares no friction. Recorded here
# so `asset_gates` can catch a source claiming `upstream_declared` while sitting
# on exactly this triple -- the shape of "we said it was measured and it was the
# loader filling in".
MUJOCO_DEFAULT_FRICTION = (1.0, 0.005, 0.0001)

# What LIBERO actually uses, measured 2026-08-19 over all 63 asset MJCFs in
# `LIBERO/libero/libero/assets`: 636 of 637 friction-carrying geoms are exactly
# this triple; the 637th is a single 0.001/0.001/0.001 low-friction box.
LIBERO_OBJECT_FRICTION = (0.95, 0.3, 0.1)


@dataclass(frozen=True)
class PhysicsProvenance:
    """Mass, friction, inertia -- each with the SOURCE of the number named.

    Measured on LIBERO (2026-08-19): not one of its 63 asset MJCFs carries an
    explicit `<inertial mass=...>`. Every mass in the canonical baseline is
    MuJoCo's compile of a uniform `density=100` -- one tenth of water, applied
    to soup cans and wooden shelves alike. That is a legitimate convention and
    it is emphatically NOT a measurement, and the two were indistinguishable in
    the files. `mass_source` is what makes them distinguishable.
    """
    mass_kg: float
    mass_source: str
    friction: Tuple[float, float, float]
    friction_source: str
    inertia_source: str
    density_kg_m3: Optional[float] = None

    def __post_init__(self):
        if not (self.mass_kg > 0.0) or self.mass_kg != self.mass_kg:
            raise ValueError(f"mass_kg must be finite and positive; got {self.mass_kg}")
        if self.mass_source not in MASS_SOURCES:
            raise ValueError(f"mass_source must be one of {MASS_SOURCES}")
        if self.mass_source == "density_assumed" and self.density_kg_m3 is None:
            raise ValueError(
                "mass_source='density_assumed' without density_kg_m3: the assumption "
                "is the whole content of the claim and it must be readable without "
                "dividing mass by a volume nobody recorded")
        if self.friction_source not in FRICTION_SOURCES:
            raise ValueError(f"friction_source must be one of {FRICTION_SOURCES}")
        if self.inertia_source not in INERTIA_SOURCES:
            raise ValueError(f"inertia_source must be one of {INERTIA_SOURCES}")
        if len(self.friction) != 3:
            raise ValueError("friction is (sliding, torsional, rolling)")
        if any(f < 0.0 for f in self.friction):
            raise ValueError(f"friction components must be non-negative: {self.friction}")


# --------------------------------------------------------------------------
# 5. render availability
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderAvailability:
    """Can both renderers draw it, and how far apart are they.

    `has_texture and not has_uv` is refused rather than warned: MJWarp's
    `render.py` defaults `uv=(0,0)` and only overwrites it from
    `mesh_texcoord`, so a textured mesh with no texcoords renders as **one flat
    texel**. That is the exact signature of defect B in `docs/09`
    (libero_object only, gain<1, R>G>B, affine explains 70-84%) and it looks
    like a colour-space bug rather than a missing attribute.

    `render_mae_vs_cpu` may not be recorded without `render_mae_noise_floor`.
    `CONTEXT.md` 本底: an effect smaller than its own criterion's floor is not a
    finding, and a render MAE with no floor beside it has been read as one.
    """
    has_texture: bool
    has_uv: bool
    cpu_render_ok: bool
    mjwarp_render_ok: bool
    texture_files: List[str] = field(default_factory=list)
    render_mae_vs_cpu: Optional[float] = None
    render_mae_noise_floor: Optional[float] = None

    def __post_init__(self):
        if self.has_texture and not self.has_uv:
            raise ValueError(
                "textured mesh with no UVs: MJWarp renders it as a single flat "
                "texel (render.py defaults uv=(0,0)), which reads downstream as a "
                "colour/gain defect rather than a missing attribute")
        if self.has_texture and not self.texture_files:
            raise ValueError("has_texture=True but no texture file was named")
        if (self.render_mae_vs_cpu is not None) != (self.render_mae_noise_floor is not None):
            raise ValueError(
                "render_mae_vs_cpu and render_mae_noise_floor travel together. A "
                "render gap without its noise floor is not a measurement "
                "(CONTEXT.md 本底), and a floor with no gap measures nothing.")
        if self.render_mae_noise_floor is not None and self.render_mae_noise_floor < 0:
            raise ValueError("noise floor must be non-negative")


# --------------------------------------------------------------------------
# 6. the correspondence to LIBERO, the interface standard
# --------------------------------------------------------------------------

# The three sites robosuite's `MujocoXMLObject` requires; LIBERO and RoboCasa
# both inherit the convention. Measured 2026-08-19: 47/47 LIBERO object MJCFs
# carry all three. An object without them loads and then fails at placement
# time, inside the sampler, with an error about a missing site.
ROBOSUITE_REQUIRED_SITES = ("bottom_site", "top_site", "horizontal_radius_site")


@dataclass(frozen=True)
class LiberoInterfaceBinding:
    """How this asset corresponds to the LIBERO interface standard.

    LIBERO is this pipeline's canonical baseline AND its interface standard, so
    "ingested" cannot mean "there is an MJCF somewhere" -- it has to mean the
    asset drops into the same slots the baseline occupies. That is what this
    records, and every field is something a LIBERO asset has.
    """
    mjcf_path_rel: str
    mjcf_sha256: str
    body_name: str
    sites_present: Dict[str, bool]
    joint_type: str                  # "free" | "fixed" | "articulated"
    robosuite_object_class: str      # e.g. "MujocoXMLObject"
    visual_geom_group: int
    collision_geom_group: int
    bddl_object_category: Optional[str] = None
    success_predicate_ready: bool = False

    def __post_init__(self):
        if not _HEX64.match(self.mjcf_sha256 or ""):
            raise ValueError("mjcf_sha256 must be a 64-hex content hash")
        missing = [s for s in ROBOSUITE_REQUIRED_SITES
                   if not self.sites_present.get(s, False)]
        if missing:
            raise ValueError(
                f"{self.body_name}: missing robosuite object sites {missing}. All "
                f"47 LIBERO object MJCFs carry all three; without them the asset "
                f"loads and then fails inside the placement sampler.")
        if self.joint_type not in ("free", "fixed", "articulated"):
            raise ValueError(f"unknown joint_type {self.joint_type!r}")
        if self.visual_geom_group == self.collision_geom_group:
            raise ValueError(
                f"visual and collision geoms share group {self.visual_geom_group}. "
                f"LIBERO puts collision in group 0 (contype/conaffinity nonzero) and "
                f"visual in group 1 (both zero); merging them is how robosuite's "
                f"objects ended up with an implicit convex hull nobody declared.")
        if self.success_predicate_ready and not self.bddl_object_category:
            raise ValueError(
                "success_predicate_ready=True without a bddl_object_category: the "
                "BDDL predicate resolves objects by category, so there is nothing "
                "for a predicate to bind to")


# --------------------------------------------------------------------------
# the asset, and the source manifest
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GateResult:
    """One gate's verdict. `PASS`/`FAIL` plus the measurement it was made from.

    The measurement is kept next to the verdict because `docs/15` §4 records
    what happens when only the verdict survives: a threshold's meaning changes
    (`render_mae_threshold: 20` before and after the MAE definition moved) and
    the stored boolean cannot show it.
    """
    gate: str
    passed: bool
    measured: Dict[str, Any]
    threshold: Dict[str, Any]
    detail: str = ""

    def __post_init__(self):
        if not self.gate:
            raise ValueError("gate must be named")
        if not self.threshold:
            raise ValueError(
                f"{self.gate}: a gate result with no threshold recorded cannot be "
                f"re-judged later; store what it was compared against")
        if GATE_SUITE_VERSION_KEY not in self.threshold:
            raise ValueError(
                f"{self.gate}: gate result has no suite version; an unversioned "
                f"PASS cannot be distinguished from a verdict made under old "
                f"thresholds or measurement semantics")
        if GATE_SUITE_SEMANTIC_SHA256_KEY not in self.threshold:
            raise ValueError(
                f"{self.gate}: gate result has no suite semantic hash")


def frozen_gate_threshold(values: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the immutable gate-suite identity to a threshold payload."""
    out = dict(values)
    out[GATE_SUITE_VERSION_KEY] = GATE_SUITE_VERSION
    out[GATE_SUITE_SEMANTIC_SHA256_KEY] = GATE_SUITE_SEMANTIC_SHA256
    return out


def assert_gate_result_current(result: GateResult) -> None:
    """Refuse a verdict made by any suite other than the current frozen one.

    Stamps written by the old ``ast.dump``-based hash for the same gate AST are
    accepted: v1 (Python 3.10) and v2 (Python 3.13) pin the same semantics as
    v3, so swapping the hash algorithm must not invalidate historical PASSes.
    """
    version = result.threshold.get(GATE_SUITE_VERSION_KEY)
    sha = result.threshold.get(GATE_SUITE_SEMANTIC_SHA256_KEY)
    if (version, sha) == (GATE_SUITE_VERSION, GATE_SUITE_SEMANTIC_SHA256):
        return
    if (version, sha) in GATE_SUITE_EQUIVALENT_STAMPS:
        return
    if version != GATE_SUITE_VERSION:
        raise ValueError(
            f"{result.gate}: gate suite version "
            f"{version!r} is not current "
            f"version {GATE_SUITE_VERSION}")
    raise ValueError(
        f"{result.gate}: gate suite semantic hash is stale; re-run the gate")


# The eight gates, named once. `asset_gates.py` implements exactly these and
# `assert_ingested` requires exactly these -- a gate added to one and not the
# other is caught by `test_asset_gates.py::test_gate_names_agree`.
REQUIRED_GATES = (
    "watertight",
    "scale",
    "frame",
    "coacd",
    "collision",
    "mass",
    "friction",
    "render",
)
REQUIRED_CPU_GATES = tuple(gate for gate in REQUIRED_GATES if gate != "render")


def passed_gate_set(gates: Dict[str, GateResult],
                    required=REQUIRED_GATES) -> bool:
    """True only when every required gate is present, no extra is substituted,
    and every verdict passes.  In particular, the empty set is never success.
    """
    return set(gates) == set(required) and all(gates[g].passed for g in required)


@dataclass
class IngestedAsset:
    """One asset, complete. Anything absent here is absent, not defaulted."""
    name: str
    geometry_hash: str
    visual_mesh_sha256: str
    source: SourceRef
    units: UnitsFrame
    collision: CollisionProvenance
    physics: PhysicsProvenance
    render: RenderAvailability
    libero: LiberoInterfaceBinding
    gates: Dict[str, GateResult] = field(default_factory=dict)
    n_vertices: int = 0
    extents_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if not _HEX64.match(self.visual_mesh_sha256 or ""):
            raise ValueError(f"{self.name}: visual_mesh_sha256 must be 64-hex")
        if self.collision.derived_from != self.geometry_hash:
            raise ValueError(
                f"{self.name}: collision.derived_from {self.collision.derived_from!r} "
                f"is not this asset's geometry_hash {self.geometry_hash!r} -- the "
                f"decomposition is attached to a different lineage")


@dataclass
class SourceIngestManifest:
    """Everything we hold about one ingested source.

    Same read/write asymmetry rule as `ReleaseManifest`: both directions go
    through this class, because a hand-written writer and a parsing reader are
    two implementations of one contract and they drift.
    """
    source: str
    assets: Dict[str, IngestedAsset] = field(default_factory=dict)
    code_commit: str = ""
    code_module_sha256: str = ""
    code_dirty: bool = True
    notes: str = ""
    schema_version: int = SCHEMA_VERSION

    def to_json(self, path: str) -> None:
        payload = asdict(self)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=list)
        os.replace(tmp, path)


def assert_ingested(asset: IngestedAsset) -> None:
    """The executable form of the 充要条件. Raises, naming the failed clause.

    Every clause here is already enforced by a `__post_init__` above EXCEPT the
    two that need the whole asset at once: that the frame actually lands Z-up,
    and that all eight gates ran and passed. Those two are the reason this
    function exists rather than the dataclasses being enough on their own.
    """
    if asset.units.target_up_axis() != TARGET_UP_AXIS:
        raise ValueError(
            f"{asset.name}: source up axis {asset.units.source_up_axis!r} lands on "
            f"{asset.units.target_up_axis()!r} under the declared permutation, not "
            f"{TARGET_UP_AXIS!r}. A Y-up source ingested with a Z-up label stands "
            f"the object on its side and every grasp pose learned on it is wrong.")
    missing = [g for g in REQUIRED_GATES if g not in asset.gates]
    if missing:
        raise ValueError(
            f"{asset.name}: gates never ran: {missing}. An asset with a gate "
            f"MISSING and an asset with a gate FAILING serialise the same way "
            f"unless the absence is refused here.")
    failed = [g for g in REQUIRED_GATES if not asset.gates[g].passed]
    if failed:
        raise ValueError(f"{asset.name}: gates failed: {failed}")
    stale = []
    for gate in REQUIRED_GATES:
        try:
            assert_gate_result_current(asset.gates[gate])
        except ValueError:
            stale.append(gate)
    if stale:
        raise ValueError(
            f"{asset.name}: gate verdicts were produced by a different suite: "
            f"{stale}. Re-run them; a historical PASS is evidence, not a current "
            f"admission decision.")
    extra = [g for g in asset.gates if g not in REQUIRED_GATES]
    if extra:
        raise ValueError(
            f"{asset.name}: unknown gates {extra} -- a gate that is not in "
            f"REQUIRED_GATES is not part of the contract, and recording it here "
            f"makes the asset look better checked than it is")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
