#!/usr/bin/env python3
"""The eight gates an external asset must pass. Every one of them REFUSES.

`CONTEXT.md`: 门禁 is a check that raises or exits non-zero. A check that prints
a number and continues is not one, whatever it is called -- the render-parity
measurement existed and printed for a year without gating anything, which is how
a corpus got built on mirrored images.

So each `gate_*` below raises `GateRejection` by default. `check_*` returns the
`GateResult` without raising and exists for reporting and for the tests that
prove each gate goes red; production paths call `gate_*`.

## Where the thresholds come from

None of these numbers is a round number someone liked. Each is either

  (a) BINARY -- no threshold at all (watertight, convex, sites present); or
  (b) MEASURED on the LIBERO baseline population, because LIBERO is this
      pipeline's canonical baseline *and* its interface standard, so "what the
      baseline actually does" is the only defensible band; or
  (c) INHERITED from an existing calibrated constant in this repo, cited; or
  (d) PHYSICAL -- a material constant, cited, and flagged as the weakest kind.

`THRESHOLDS` carries the provenance string for every one of them, and
`test_asset_gates.py` asserts that no threshold is left without one.

## The measurements this file is calibrated on (2026-08-19)

Over `LIBERO/libero/libero/assets`, 63 MJCFs / 47 manipulable object MJCFs:

    longest bbox edge (m)      min 0.0632 (popcorn)  med 0.1428  max 0.4400 (desk_caddy)
    visual mesh watertight     0 / 47      <- gating the VISUAL mesh would
                                              reject the entire baseline
    visual mesh has UV         47 / 47
    explicit <inertial mass>   0 / 63      <- every baseline mass is a compile
                                              of a uniform density=100
    friction triples in use    636/637 geoms are (0.95, 0.3, 0.1); 1 is 0.001^3
    nonzero geom margin        0 / 63 MJCFs
    robosuite object sites     47 / 47 carry all three
    collision geoms            group 0, contype=1, conaffinity=1  (542 box + 14 mesh)
    visual geoms               group 1, contype=0, conaffinity=0  (68 mesh + 1 box)

📌 The `0/47 watertight` row is the single most load-bearing measurement here.
The obvious form of a "watertight gate" -- require the mesh to be closed --
rejects LIBERO itself. So the gate is on the COLLISION parts, where closure is
both required and achievable, and the visual mesh's watertightness is recorded
as data rather than gated.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ingest_contracts import (
    GATE_SUITE_SEMANTIC_SHA256, GATE_SUITE_VERSION, GateResult,
    LIBERO_OBJECT_FRICTION, MUJOCO_DEFAULT_FRICTION, REQUIRED_GATES,
    TARGET_UP_AXIS, UnitsFrame, frozen_gate_threshold,
)


class GateRejection(Exception):
    """Raised by a gate that refuses. Carries the result so the caller can log it."""

    def __init__(self, result: GateResult):
        self.result = result
        super().__init__(f"gate {result.gate!r} REJECTED: {result.detail}")


@dataclass(frozen=True)
class Threshold:
    value: Any
    provenance: str

    def __post_init__(self):
        if not self.provenance:
            raise ValueError("a threshold without a provenance is a guess with a decimal point")


THRESHOLDS: Dict[str, Threshold] = {
    # ---- 1. watertight -----------------------------------------------------
    "part_convex_relative_volume_gap": Threshold(
        3 * 0.01 * 0.0265,      # = 7.95e-4, DERIVED from max_normalized_hausdorff
        "DERIVED, corrected 2026-08-20. The first version was 1e-6, borrowed from "
        "coacd_asset_pipeline.CONVEX_REPAIR_LIMITS -- but that constant is the "
        "limit under which the pipeline is willing to REPAIR a part, not the limit "
        "at which a part counts as convex. Borrowing a repair-decision bound as an "
        "acceptance bound is the same provenance error as the others found this "
        "round, and it showed: measured over all 141 CoACD parts we produced, the "
        "relative volume gap is CONTINUOUS -- p50 2.4e-7, p90 8.3e-7, p95 1.2e-6, "
        "max 3.1e-6, with the top 20 values walking smoothly from 3.1e-6 to 7.1e-7. "
        "1e-6 cuts through the middle of it and refused 10 of 141 parts for being "
        "on the wrong side of an arbitrary line. (trimesh's own `is_convex` "
        "disagrees with the volume-gap criterion outright: the WORST part, at "
        "3.06e-6, reports is_convex=True while a 1.66e-6 part reports False.)\n"
        "The bound is now derived from the criterion that actually matters. MuJoCo "
        "hulls every mesh collision geom regardless, so the only harm a slightly "
        "non-convex part can do is move the geometry the coacd gate measured "
        "fidelity on. A relative VOLUME gap g is a relative LINEAR deviation of "
        "about g/3; requiring that to stay under 1% of the fidelity budget "
        "(max_normalized_hausdorff) gives g <= 3 * 0.01 * 0.0265. All 141 measured "
        "parts clear it by 260x, and a materially non-convex part (an L-shape, "
        "g ~ 0.2) is still refused by 250x."),
    "min_part_volume_m3": Threshold(
        1e-12,
        "physical/numeric: a convex part below 1e-12 m^3 is a 1 micron cube -- "
        "smaller than float32 mesh storage can represent at object scale"),

    # ---- 2. scale ----------------------------------------------------------
    "min_longest_edge_m": Threshold(
        0.0316,
        "measured: LIBERO's smallest manipulable object (popcorn) is 0.0632 m on "
        "its longest bbox edge; the gate sits one factor of 2 below it"),
    "max_longest_edge_m": Threshold(
        0.880,
        "measured: LIBERO's largest manipulable object (desk_caddy) is 0.4400 m; "
        "the gate sits one factor of 2 above it. ⚠ KNOWN BLIND SPOT: this band "
        "catches a x100/x1000/x39.4 unit error on any object and a x10 error only "
        "on objects above 0.088 m -- 43 of the 47 baseline objects. A x10 error on "
        "the four smallest passes. The frame gate's round-trip check, not this "
        "band, is what catches a transform applied twice."),

    # ---- 3. frame ----------------------------------------------------------
    "aabb_roundtrip_rel_tol": Threshold(
        1e-4,
        "numeric: MuJoCo stores mesh vertices as float32 (relative eps 1.2e-7); "
        "the gate sits ~800x above that so it cannot fire on rounding, and ~1e4 x "
        "below the smallest real error it must catch (a 1% scale slip)"),

    # ---- 4. coacd ----------------------------------------------------------
    "max_normalized_hausdorff": Threshold(
        0.0265,
        "measured, docs/02 §3.3: the four LIBERO assets whose CoACD candidates "
        "cleared the visual-identity and official-semantics gates had normalized "
        "sampled-symmetric Hausdorff 0.0122 (plate) / 0.0178 (frypan) / 0.0201 "
        "(black bowl) / 0.0265 (ramekin). The gate is the WORST of the four, "
        "unrounded -- a new asset may be no worse than the worst thing we accepted."),
    "max_part_count": Threshold(
        42,
        "SELF-CONSISTENCY with the Hausdorff threshold above, corrected 2026-08-20. "
        "The first version was 20, inherited from docs/03 §2's capped sweep, while "
        "max_normalized_hausdorff came from docs/06 §3's UNCAPPED sweep -- two "
        "different runs. That combination is unsatisfiable: docs/06's knee for "
        "akita_black_bowl is 28-42 parts, so an asset behaving exactly like the "
        "baseline bowl could not reach 0.0201 within 20 parts. 42 is the largest "
        "knee in the sweep the threshold came from, so the cap can no longer "
        "exclude a decomposition the threshold was measured at.\n"
        "⚠ This bound is about COST, not fidelity, and docs/10 §3.4 already ruled "
        "that speed is the wrong axis for judging collision geometry (collision is "
        "11.88% of the loop; the end-to-end >=1.10x gate was abolished as "
        "unreachable). Its prescribed replacement is a non-regression throughput "
        "gate, `bare >= 1.00x`. THAT GATE IS NOT IMPLEMENTED -- see the report's "
        "存疑 section. 42 is a placeholder that is at least self-consistent, not "
        "the right criterion."),

    # ⚠ EVERY dynamic threshold in this file (penetration, slide) is calibrated
    # inside LIBERO's contact regime and is meaningless outside it. Measured
    # 2026-08-19: robosuite's base.xml runs `impratio=20 cone=elliptic`, and all
    # 637 LIBERO asset geoms carry `solimp="0.998 0.998 0.001" solref="0.001 1"`.
    # The same calibration slab under MuJoCo's DEFAULT contact reads 3.23 mm of
    # penetration (4x the gate) and creeps 7.46 mm on a slope it should hold
    # (19000x the LIBERO-regime value of 0.0004 mm). A threshold calibrated in
    # the wrong regime is not a loose threshold, it is a different measurement.
    # ---- 5. collision ------------------------------------------------------
    "max_geom_margin": Threshold(
        0.0,
        "measured: 0 of 63 LIBERO asset MJCFs use a nonzero margin, AND docs/05 "
        "records white_yellow_mug's 10 nonzero-margin geoms being refused by "
        "MJWarp's MULTICCD/NATIVECCD path. Nonzero margin is both off-convention "
        "and known to break the target backend."),
    "settle_steps": Threshold(
        1500,
        "measured: 3.0 s at the 0.002 s 物理子步. Not chosen for roundness -- at "
        "500 steps the calibration slab still reads 0.83 mm of penetration "
        "because it has not settled, and 0.83 mm would then have become the "
        "threshold. 1500 is where the 42-asset LIBERO measurement below is taken."),
    "max_collision_visual_offset": Threshold(
        0.453,
        "measured on the baseline: over 42 LIBERO object MJCFs the centroid of "
        "the collidable geoms' AABB sits p50 0.0259 / p95 0.0801 / worst 0.2266 "
        "of the VISUAL bbox diagonal away from the visual centroid (worst is "
        "moka_pot_handle, a legitimately offset sub-part). The gate is 2x that "
        "worst baseline asset. This criterion exists because physics cannot see "
        "the defect: a collision box displaced a metre sideways is a well-formed "
        "rigid body that lands on the floor and reports contacts happily."),
    "max_penetration_m": Threshold(
        1.6e-4,
        "measured on the baseline: 42 LIBERO object MJCFs dropped onto a plane "
        "under robosuite's own runtime options (impratio=20, cone=elliptic) and "
        "LIBERO's own solimp/solref rest at p50 0.0001 mm / p95 0.0002 mm, worst "
        "asset alphabet_soup at 0.0790 mm. The gate is 2x the worst baseline "
        "asset. ⚠ This is RESTING penetration; the same population peaks at "
        "4.50 mm during IMPACT, and an earlier draft of this threshold was 30x "
        "too loose because it read the impact value."),

    # ---- 6. mass -----------------------------------------------------------
    "mass_rel_tol": Threshold(
        1e-6,
        "inherited: docs/02 §3.3 reports 'compiled mass/inertia max delta = 0' "
        "for the black-bowl candidate once mass was explicitly frozen; 1e-6 "
        "allows float round-trip and nothing else"),
    "min_density_kg_m3": Threshold(
        15.0,
        "physical: expanded polystyrene, the lightest solid that appears as a "
        "manipulable household object, is 15-30 kg/m^3"),
    "max_density_kg_m3": Threshold(
        11400.0,
        "physical: lead is 11340 kg/m^3, the densest material a household "
        "manipulation object is made of. ⚠ WEAKEST PROVENANCE of the eight: this "
        "band is 760x wide and catches a x1000 mass/volume unit error, nothing "
        "subtler. LIBERO's own uniform density=100 sits inside it."),

    # ---- 7. friction -------------------------------------------------------
    "friction_incline_margin_deg": Threshold(
        5.0,
        "chosen so the two probe angles differ by a factor tan(θ+5°)/tan(θ-5°) "
        "≈ 1.4 in effective μ at θ=atan(0.95)=43.5° -- wider than MuJoCo's "
        "contact-softness slop and narrower than any friction value we would "
        "want to distinguish"),
    "friction_slide_threshold_m": Threshold(
        5e-3,
        "measured: see `measure_static_drift()` -- the displacement of a resting "
        "object on a level plane over the same 1.0 s window is the noise floor "
        "this must clear, and it is ~1e-5 m. 5 mm is 500x that floor and 8% of "
        "the smallest baseline object."),
    "max_sliding_friction": Threshold(
        2.0,
        "physical: rubber on dry asphalt, ~1.0-2.0, is the highest tabulated dry "
        "coefficient for pairs that occur in manipulation. ⚠ weak provenance."),

    # ---- 8. render ---------------------------------------------------------
    "min_render_std": Threshold(
        1.0,
        "measured against the failure it exists for: a textured mesh with no UVs "
        "renders as ONE flat texel under MJWarp (render.py defaults uv=(0,0)), "
        "so its per-image std over the object's pixels is exactly 0. A std of 1 "
        "grey level is the smallest value distinguishable from that."),
    "render_mae_baseline_quantile": Threshold(
        1.0,
        "口径: the threshold is not a number, it is the MAX over LIBERO baseline "
        "assets measured IN THE SAME RIG in the same run. CONTEXT.md 本底: an "
        "effect below its own criterion's floor is not a finding, and docs/09 "
        "shows per-task MAE spanning 17x inside one suite -- so a fixed constant "
        "(the old render_mae_threshold=20) is a different measurement per asset. "
        "A new asset must be no worse than the worst baseline asset in the same rig."),
}


def _t(key: str):
    return THRESHOLDS[key].value


def _result(gate: str, passed: bool, measured: dict, threshold_keys: Sequence[str],
            detail: str) -> GateResult:
    return GateResult(
        gate=gate, passed=passed, measured=measured,
        threshold=frozen_gate_threshold(
            {k: THRESHOLDS[k].value for k in threshold_keys}),
        detail=detail)


def compute_gate_suite_semantic_sha256(path: Optional[str] = None) -> str:
    """Hash executable gate semantics, independent of comments and line numbers.

    All top-level functions/classes plus the threshold and dispatch tables are
    canonicalised through ``ast.dump``.  Runtime values imported from the
    contract are included explicitly so changing a contact convention cannot
    preserve the hash merely because the import spelling stayed the same.
    """
    source_path = path or __file__
    with open(source_path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=source_path)
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names = []
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names.append(target.id)
            if set(names) & {"THRESHOLDS", "GATE_FUNCS"}:
                nodes.append(node)
    payload = {
        "ast": [ast.dump(node, annotate_fields=True, include_attributes=False)
                for node in nodes],
        "required_gates": list(REQUIRED_GATES),
        "libero_object_friction": list(LIBERO_OBJECT_FRICTION),
        "mujoco_default_friction": list(MUJOCO_DEFAULT_FRICTION),
        "target_up_axis": TARGET_UP_AXIS,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def gate_suite_manifest() -> Dict[str, Any]:
    """Return the frozen identity and independently recomputed implementation hash."""
    return {
        "version": GATE_SUITE_VERSION,
        "expected_semantic_sha256": GATE_SUITE_SEMANTIC_SHA256,
        "actual_semantic_sha256": compute_gate_suite_semantic_sha256(),
        "required_gates": list(REQUIRED_GATES),
    }


def assert_gate_suite_frozen() -> None:
    actual = compute_gate_suite_semantic_sha256()
    if GATE_SUITE_SEMANTIC_SHA256 != "UNFROZEN" and actual != GATE_SUITE_SEMANTIC_SHA256:
        raise RuntimeError(
            "asset gate semantics changed without a suite-version freeze update: "
            f"expected {GATE_SUITE_SEMANTIC_SHA256}, actual {actual}. Audit the "
            "change, bump GATE_SUITE_VERSION, and record the new hash.")


def _enforce(res: GateResult, strict: bool) -> GateResult:
    if strict and not res.passed:
        raise GateRejection(res)
    return res


# ==========================================================================
# 1. watertight
# ==========================================================================

def check_watertight(collision_part_paths: Sequence[str],
                     visual_mesh_path: str) -> GateResult:
    """Collision parts must be closed, convex and non-degenerate.

    ⚠ The VISUAL mesh is deliberately not gated on closure. Measured on the
    baseline: 0 of 47 LIBERO object meshes are watertight, so a gate on the
    visual mesh would refuse LIBERO itself -- which is the canonical baseline
    this pipeline is defined against. Its closure is recorded as data.
    """
    import trimesh

    if not collision_part_paths:
        return _result("watertight", False, {"n_parts": 0},
                       ["part_convex_relative_volume_gap", "min_part_volume_m3"],
                       "no collision parts at all: nothing to close")
    bad: List[str] = []
    vols, gaps = [], []
    for p in collision_part_paths:
        m = trimesh.load(p, force="mesh", process=False)
        name = os.path.basename(p)
        if not m.is_watertight:
            bad.append(f"{name}: not watertight")
            continue
        v = float(abs(m.volume))
        vols.append(v)
        if v < _t("min_part_volume_m3"):
            bad.append(f"{name}: volume {v:.3e} m^3 below {_t('min_part_volume_m3'):.0e}")
            continue
        hull_v = float(abs(m.convex_hull.volume))
        gap = abs(hull_v - v) / max(hull_v, 1e-30)
        gaps.append(gap)
        if gap > _t("part_convex_relative_volume_gap"):
            bad.append(f"{name}: non-convex, relative volume gap {gap:.3e}")

    vm = trimesh.load(visual_mesh_path, force="mesh", process=False)
    measured = {
        "n_parts": len(collision_part_paths),
        "total_part_volume_m3": float(sum(vols)),
        "max_relative_convexity_gap": float(max(gaps)) if gaps else 0.0,
        "visual_mesh_watertight": bool(vm.is_watertight),   # recorded, not gated
        "visual_mesh_faces": int(len(vm.faces)),
    }
    if len(vm.faces) < 4:
        bad.append(f"visual mesh has {len(vm.faces)} faces: not a solid")
    return _result("watertight", not bad, measured,
                   ["part_convex_relative_volume_gap", "min_part_volume_m3"],
                   "; ".join(bad) if bad else
                   f"{len(collision_part_paths)} parts all watertight and convex")


def gate_watertight(collision_part_paths, visual_mesh_path, *, strict=True):
    return _enforce(check_watertight(collision_part_paths, visual_mesh_path), strict)


# ==========================================================================
# 2. scale
# ==========================================================================

def check_scale(extents_m: Sequence[float]) -> GateResult:
    e = np.asarray(extents_m, dtype=float)
    longest = float(e.max()) if e.size else 0.0
    lo, hi = _t("min_longest_edge_m"), _t("max_longest_edge_m")
    ok = bool(np.isfinite(longest) and lo <= longest <= hi)
    detail = (f"longest bbox edge {longest:.4f} m in [{lo}, {hi}]" if ok else
              f"longest bbox edge {longest:.6g} m outside [{lo}, {hi}] -- "
              f"a factor of {longest / 0.1428:.3g} against LIBERO's median object")
    return _result("scale", ok, {"extents_m": e.tolist(), "longest_edge_m": longest},
                   ["min_longest_edge_m", "max_longest_edge_m"], detail)


def gate_scale(extents_m, *, strict=True):
    return _enforce(check_scale(extents_m), strict)


# ==========================================================================
# 3. frame
# ==========================================================================

def invariant_scale(vertices) -> float:
    """Circumradius about the centroid: a size that does not depend on the frame.

    ⚠ This exists because the obvious quantity -- the AABB -- is NOT comparable
    across MuJoCo's compiler. Measured 2026-08-19 on YCB's master chef can:
    the raw OBJ and MuJoCo's `mesh_vert` hold the same 8006 vertices, and their
    AABBs differ by 0.65% because MuJoCo translates a mesh to its centre of mass
    and ROTATES it onto the principal axes of inertia. Comparing AABBs across
    that rotation reports a scale error where there is none, which is exactly
    what the first version of this gate did.
    """
    v = np.asarray(vertices, dtype=float)
    return float(np.linalg.norm(v - v.mean(axis=0), axis=1).max())


def check_frame(units: UnitsFrame, source_extents: Sequence[float],
                compiled_extents: Sequence[float],
                source_signed_volume: Optional[float] = None,
                source_circumradius: Optional[float] = None,
                compiled_circumradius: Optional[float] = None) -> GateResult:
    """Three things, and all three have been wrong somewhere in this space.

    (a) the source's up axis must land on z after the declared permutation;
    (b) the size MuJoCo compiled must equal the declared transform of the
        source size -- this is what catches a transform applied twice, or
        not at all, independently of whether the result happens to be a
        plausible size. When circumradii are supplied the comparison uses them,
        because they survive MuJoCo's principal-axis alignment and an AABB
        does not (see `invariant_scale`);
    (c) the map must not mirror. `UnitsFrame` already refuses a negative
        determinant, so (c) here re-checks it against the actual geometry: a
        mesh whose signed volume went negative was flipped somewhere other than
        the declared transform.
    """
    problems: List[str] = []
    landed = units.target_up_axis()
    if landed != TARGET_UP_AXIS:
        problems.append(f"up axis {units.source_up_axis!r} lands on {landed!r}, not z")

    if source_circumradius is not None and compiled_circumradius is not None:
        expected = float(source_circumradius) * units.scale_to_meters
        got = float(compiled_circumradius)
        rel = abs(got - expected) / max(abs(expected), 1e-12)
        basis = "circumradius"
        expected_repr, got_repr = expected, got
    else:
        src = np.asarray(source_extents, dtype=float)
        # extents transform by permuting and scaling; sign does not affect a size
        perm = np.asarray(units.axis_permutation, dtype=int)
        exp_v = np.abs(src[perm]) * units.scale_to_meters
        got_v = np.asarray(compiled_extents, dtype=float)
        denom = np.maximum(np.abs(exp_v), 1e-12)
        rel = (float(np.max(np.abs(got_v - exp_v) / denom))
               if got_v.size == 3 else float("inf"))
        basis = "aabb"
        expected_repr, got_repr = exp_v.tolist(), got_v.tolist()
    if not (rel <= _t("aabb_roundtrip_rel_tol")):
        problems.append(
            f"compiled {basis} {got_repr} vs declared-transform "
            f"{expected_repr}: relative residual {rel:.3e} > "
            f"{_t('aabb_roundtrip_rel_tol'):.0e}")

    if source_signed_volume is not None and source_signed_volume < 0:
        problems.append(
            f"source signed volume {source_signed_volume:.3e} < 0: the mesh is "
            f"inside-out or mirrored outside the declared transform")

    return _result("frame", not problems,
                   {"landed_up_axis": landed, "comparison_basis": basis,
                    "expected": expected_repr, "compiled": got_repr,
                    "rel_residual": rel,
                    "source_signed_volume": source_signed_volume},
                   ["aabb_roundtrip_rel_tol"],
                   "; ".join(problems) if problems else
                   f"up axis -> z, {basis} round-trip residual {rel:.2e}")


def gate_frame(units, source_extents, compiled_extents, source_signed_volume=None,
               *, strict=True, **kw):
    return _enforce(
        check_frame(units, source_extents, compiled_extents, source_signed_volume,
                    **kw), strict)


# ==========================================================================
# 4. coacd
# ==========================================================================

def check_coacd(normalized_hausdorff: float, part_count: int,
                all_parts_convex: bool, *,
                under_coverage: float = None, over_coverage: float = None,
                measurement: str = "surface_hausdorff") -> GateResult:
    """⚠ `measurement` names WHICH quantity `normalized_hausdorff` is.

    `coacd_surface_metrics.measure_surface_hausdorff` and
    `coacd_solid_metrics.measure_solid_coverage` are not the same measurement,
    and the first one is defective for any decomposition with more than one
    part (its exterior filter keeps the walls where two parts meet -- see that
    module's docstring). Recording which one produced the number is the whole
    point of `GateResult.measured`: a threshold compared against the wrong
    quantity is the failure this repo calls 换分母.
    """
    problems = []
    if not (normalized_hausdorff <= _t("max_normalized_hausdorff")):
        problems.append(
            f"normalized symmetric Hausdorff {normalized_hausdorff:.5f} > "
            f"{_t('max_normalized_hausdorff')} (the worst LIBERO candidate we accepted)")
    if part_count > _t("max_part_count"):
        problems.append(f"{part_count} parts > cap {_t('max_part_count')}")
    if part_count < 1:
        problems.append("zero parts")
    if not all_parts_convex:
        problems.append("at least one part is not convex")
    return _result("coacd", not problems,
                   {"normalized_hausdorff": float(normalized_hausdorff),
                    "part_count": int(part_count),
                    "all_parts_convex": bool(all_parts_convex),
                    "measurement": measurement,
                    "under_coverage_normalized": under_coverage,
                    "over_coverage_normalized": over_coverage},
                   ["max_normalized_hausdorff", "max_part_count"],
                   "; ".join(problems) if problems else
                   f"Hausdorff {normalized_hausdorff:.5f} of bbox diagonal, "
                   f"{part_count} parts")


def gate_coacd(normalized_hausdorff, part_count, all_parts_convex, *, strict=True, **kw):
    return _enforce(
        check_coacd(normalized_hausdorff, part_count, all_parts_convex, **kw), strict)


# ==========================================================================
# 5. collision
# ==========================================================================

def check_collision(model, data=None, *, body_name: Optional[str] = None,
                    contacts_seen: Optional[int] = None,
                    max_penetration: Optional[float] = None,
                    collision_visual_offset: Optional[float] = None) -> GateResult:
    """Structural conformance to the LIBERO convention, plus proof of contact.

    Structural half is measured off the COMPILED model, not the XML text: an
    attribute inherited from a `<default>` class is invisible in the element and
    entirely real at runtime, and that is precisely how robosuite's objects came
    to have collision geometry nobody declared.

    Dynamic half exists because the structural half cannot see a collision set
    that is present, well-formed and in the wrong place. `contacts_seen` and
    `max_penetration` come from `simulate_settle()`.
    """
    import mujoco

    problems: List[str] = []
    n_col = n_vis = 0
    margins = []
    for g in range(model.ngeom):
        grp = int(model.geom_group[g])
        ct = int(model.geom_contype[g])
        ca = int(model.geom_conaffinity[g])
        margins.append(float(model.geom_margin[g]))
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        collidable = bool(ct or ca)
        if collidable:
            n_col += 1
            if grp != 0:
                problems.append(f"{name}: collidable but group={grp}, LIBERO uses group 0")
            if np.all(np.asarray(model.geom_size[g]) <= 0) and \
               int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                problems.append(f"{name}: zero-size collidable geom")
        else:
            n_vis += 1
            if grp == 0:
                problems.append(
                    f"{name}: non-collidable but in group 0 -- it will be drawn as "
                    f"collision geometry in every audit view")
    max_margin = max(margins) if margins else 0.0
    if max_margin > _t("max_geom_margin"):
        problems.append(
            f"geom margin {max_margin} > {_t('max_geom_margin')}: off-convention for "
            f"LIBERO (0/63 MJCFs use it) and refused by MJWarp's MULTICCD/NATIVECCD "
            f"path (docs/05, white_yellow_mug)")
    if n_col == 0:
        problems.append("no collidable geom at all: the object is a ghost")
    if n_vis == 0:
        problems.append("no visual geom: nothing to check the collision set against")

    if collision_visual_offset is not None:
        if collision_visual_offset > _t("max_collision_visual_offset"):
            problems.append(
                f"collidable geometry sits {collision_visual_offset:.3f} visual-bbox "
                f"diagonals from the visual mesh (baseline worst 0.2266, gate "
                f"{_t('max_collision_visual_offset')}): it is well-formed and in "
                f"the wrong place, which no contact or penetration check can see")

    if contacts_seen is not None and contacts_seen <= 0:
        problems.append(
            "the object never produced a contact while settling on a plane: its "
            "collision geometry exists and is somewhere else")
    if max_penetration is not None and max_penetration > _t("max_penetration_m"):
        problems.append(
            f"resting penetration {max_penetration * 1e3:.2f} mm > "
            f"{_t('max_penetration_m') * 1e3:.2f} mm")

    return _result("collision", not problems,
                   {"n_collidable_geoms": n_col, "n_visual_geoms": n_vis,
                    "max_geom_margin": max_margin,
                    "contacts_seen": contacts_seen,
                    "max_penetration_m": max_penetration,
                    "collision_visual_offset": collision_visual_offset},
                   ["max_geom_margin", "max_penetration_m", "settle_steps",
                    "max_collision_visual_offset"],
                   "; ".join(problems) if problems else
                   f"{n_col} collidable / {n_vis} visual geoms, margin 0, "
                   f"{contacts_seen} contacts while settling")


def gate_collision(model, data=None, *, strict=True, **kw):
    return _enforce(check_collision(model, data, **kw), strict)


# ==========================================================================
# 6. mass
# ==========================================================================

def check_mass(compiled_mass: float, declared_mass: float,
               principal_inertia: Sequence[float],
               volume_m3: float) -> GateResult:
    """Mass, inertia realizability, and an effective-density sanity band.

    The inertia clause is the only one here that is a physical THEOREM rather
    than a band: for any rigid body the principal moments satisfy the triangle
    inequality I1+I2 >= I3. A body that violates it cannot exist, and MuJoCo
    will happily integrate it -- producing a rotation that looks like a solver
    bug for as long as nobody checks the inertia.
    """
    problems: List[str] = []
    if not (compiled_mass > 0) or not math.isfinite(compiled_mass):
        problems.append(f"compiled mass {compiled_mass} is not positive and finite")
    rel = abs(compiled_mass - declared_mass) / max(abs(declared_mass), 1e-30)
    if rel > _t("mass_rel_tol"):
        problems.append(
            f"compiled mass {compiled_mass:.9g} kg vs declared {declared_mass:.9g} kg "
            f"(relative {rel:.3e} > {_t('mass_rel_tol'):.0e})")
    I = sorted(float(x) for x in principal_inertia)
    if len(I) != 3 or any(x <= 0 for x in I):
        problems.append(f"principal inertia must be three positive numbers; got {I}")
    elif I[0] + I[1] < I[2] * (1 - 1e-9):
        problems.append(
            f"principal inertia {I} violates the triangle inequality "
            f"I1+I2 >= I3: no rigid body has this inertia tensor")
    density = compiled_mass / volume_m3 if volume_m3 > 0 else float("inf")
    if not (_t("min_density_kg_m3") <= density <= _t("max_density_kg_m3")):
        problems.append(
            f"effective density {density:.4g} kg/m^3 outside "
            f"[{_t('min_density_kg_m3')}, {_t('max_density_kg_m3')}]")
    return _result("mass", not problems,
                   {"compiled_mass_kg": float(compiled_mass),
                    "declared_mass_kg": float(declared_mass),
                    "principal_inertia": I, "volume_m3": float(volume_m3),
                    "effective_density_kg_m3": float(density)},
                   ["mass_rel_tol", "min_density_kg_m3", "max_density_kg_m3"],
                   "; ".join(problems) if problems else
                   f"{compiled_mass:.6g} kg, density {density:.1f} kg/m^3, "
                   f"inertia realizable")


def gate_mass(compiled_mass, declared_mass, principal_inertia, volume_m3, *, strict=True):
    return _enforce(
        check_mass(compiled_mass, declared_mass, principal_inertia, volume_m3), strict)


# ==========================================================================
# 7. friction
# ==========================================================================

def check_friction(compiled_friction: Sequence[float], friction_source: str,
                   *, slide_below: Optional[float] = None,
                   slide_above: Optional[float] = None,
                   static_drift: Optional[float] = None) -> GateResult:
    """Declared friction, and proof the simulator is USING it.

    The structural clauses catch two specific lies:

    - `friction_source='upstream_declared'` while the compiled value is exactly
      MuJoCo's loader default `(1, 0.005, 0.0001)`. For a bare-mesh source like
      YCB there is no upstream friction to declare, and claiming otherwise is
      the exact shape of "已验证" applied to something nobody set.
    - non-monotonic (sliding, torsional, rolling). LIBERO's (0.95, 0.3, 0.1)
      is strictly decreasing, as are all physical triples: torsional and rolling
      coefficients carry a length scale and are smaller by construction.

    The dynamic clauses (`slide_below` / `slide_above`) are the real gate. The
    object is placed on a plane inclined just under and just over atan(mu). If
    the declared mu is not the mu the solver uses -- because a `<default>` class
    overrode it, or because `priority`/`solmix` gave the other geom's friction
    precedence -- the two runs come out the same and this refuses.
    """
    problems: List[str] = []
    f = [float(x) for x in compiled_friction]
    if len(f) != 3:
        problems.append(f"friction must be a triple; got {f}")
        f = (f + [0.0, 0.0, 0.0])[:3]
    if any(x < 0 for x in f):
        problems.append(f"negative friction component in {f}")
    if not (f[0] >= f[1] >= f[2]):
        problems.append(
            f"friction {tuple(f)} is not (sliding >= torsional >= rolling); "
            f"LIBERO uses {LIBERO_OBJECT_FRICTION}")
    if f[0] > _t("max_sliding_friction"):
        problems.append(f"sliding friction {f[0]} > {_t('max_sliding_friction')}")
    if f[0] <= 0:
        problems.append("sliding friction of 0 makes the object unpickable")
    if (friction_source == "upstream_declared"
            and all(abs(a - b) <= 1e-12 for a, b in zip(f, MUJOCO_DEFAULT_FRICTION))):
        problems.append(
            f"friction_source='upstream_declared' but the compiled value is exactly "
            f"MuJoCo's loader default {MUJOCO_DEFAULT_FRICTION} -- nothing was "
            f"declared, the loader filled it in")

    if slide_below is not None and slide_above is not None:
        thr = _t("friction_slide_threshold_m")
        if slide_below > thr:
            problems.append(
                f"slid {slide_below * 1e3:.2f} mm on an incline BELOW atan(mu) "
                f"(threshold {thr * 1e3:.1f} mm): effective friction is lower than declared")
        if slide_above <= thr:
            problems.append(
                f"slid only {slide_above * 1e3:.2f} mm on an incline ABOVE atan(mu) "
                f"(threshold {thr * 1e3:.1f} mm): effective friction is higher than "
                f"declared, or the solver is not using this geom's friction at all")

    return _result("friction", not problems,
                   {"compiled_friction": f, "friction_source": friction_source,
                    "slide_below_atan_mu_m": slide_below,
                    "slide_above_atan_mu_m": slide_above,
                    "static_drift_m": static_drift},
                   ["max_sliding_friction", "friction_incline_margin_deg",
                    "friction_slide_threshold_m"],
                   "; ".join(problems) if problems else
                   f"mu={tuple(f)} from {friction_source}; incline probe "
                   f"{(slide_below or 0) * 1e3:.3f} mm below / "
                   f"{(slide_above or 0) * 1e3:.1f} mm above atan(mu)")


def gate_friction(compiled_friction, friction_source, *, strict=True, **kw):
    return _enforce(check_friction(compiled_friction, friction_source, **kw), strict)


# ==========================================================================
# 8. render
# ==========================================================================

def check_render(*, has_texture: bool, has_uv: bool,
                 cpu_image_std: Optional[float],
                 mjwarp_image_std: Optional[float],
                 render_mae: Optional[float],
                 baseline_mae_max: Optional[float],
                 baseline_assets: Sequence[str] = ()) -> GateResult:
    """Both renderers must draw it, and the gap must be inside the baseline's.

    The threshold is a MEASUREMENT taken in the same run, not a constant. Two
    reasons, both already paid for:

    - `CONTEXT.md` 本底: an effect below its own criterion's floor is not a
      finding. A render MAE with no floor beside it has been read as one.
    - `docs/09`: per-task MAE inside a single suite spans 17x and is bimodal.
      A fixed constant is therefore a *different* criterion for each asset, and
      comparing assets against it is the 换分母 mistake docs/12 records.

    So: render the LIBERO baseline assets in the SAME rig, in the SAME run, and
    require the new asset to be no worse than the worst of them.
    """
    problems: List[str] = []
    if has_texture and not has_uv:
        problems.append(
            "textured mesh carries no UVs: MJWarp's render.py defaults uv=(0,0) "
            "and paints the whole mesh one texel")
    for label, std in (("cpu", cpu_image_std), ("mjwarp", mjwarp_image_std)):
        if std is None:
            problems.append(f"{label} render did not run: availability is not assumable")
        elif std < _t("min_render_std"):
            problems.append(
                f"{label} render has pixel std {std:.4f} < {_t('min_render_std')}: "
                f"the object is a flat patch, which is what a missing UV or a "
                f"failed material bind looks like")
    if render_mae is not None and baseline_mae_max is None:
        problems.append(
            "render MAE recorded with no baseline floor measured in the same rig -- "
            "CONTEXT.md 本底: that is a number, not a finding")
    if render_mae is not None and baseline_mae_max is not None:
        if render_mae > baseline_mae_max:
            problems.append(
                f"render MAE {render_mae:.3f} exceeds the worst LIBERO baseline "
                f"asset in the same rig ({baseline_mae_max:.3f} over "
                f"{len(baseline_assets)} assets: {list(baseline_assets)})")
    return _result("render", not problems,
                   {"has_texture": has_texture, "has_uv": has_uv,
                    "cpu_image_std": cpu_image_std, "mjwarp_image_std": mjwarp_image_std,
                    "render_mae": render_mae, "baseline_mae_max": baseline_mae_max,
                    "baseline_assets": list(baseline_assets)},
                   ["min_render_std", "render_mae_baseline_quantile"],
                   "; ".join(problems) if problems else
                   f"both renderers OK; MAE {render_mae} vs baseline max {baseline_mae_max}")


def gate_render(*, strict=True, **kw):
    return _enforce(check_render(**kw), strict)


# ==========================================================================
# simulation helpers the dynamic halves need
# ==========================================================================

def simulate_settle(model, body_name: str, steps: Optional[int] = None) -> dict:
    """Drop the body onto the plane and report contacts + resting penetration.

    Penetration is read from `data.contact.dist` rather than from the body's z,
    because a body's z tells you nothing without knowing where its collision
    surface is -- and getting that wrong is how a hovering object passes a
    height check.
    """
    import mujoco

    steps = int(steps if steps is not None else _t("settle_steps"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise ValueError(f"no body named {body_name!r} in the compiled model")
    contacts_seen = 0
    worst_pen = 0.0
    resting_pen = 0.0
    nan_seen = False
    # The IMPACT penetration and the RESTING penetration are different
    # quantities and conflating them cost a threshold: a slab dropped 10 mm
    # peaks at 3.2 mm of penetration while it lands and settles to ~0. Only the
    # resting value says anything about whether the collision set is the right
    # size, so the gate reads the last quarter of the window.
    rest_from = steps - max(1, steps // 4)
    for i in range(steps):
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)):
            nan_seen = True
            break
        contacts_seen += int(data.ncon)
        for c in range(int(data.ncon)):
            pen = -float(data.contact.dist[c])
            worst_pen = max(worst_pen, pen)
            if i >= rest_from:
                resting_pen = max(resting_pen, pen)
    return {"contacts_seen": contacts_seen, "max_penetration": resting_pen,
            "impact_penetration": worst_pen, "nan": nan_seen,
            "final_z": float(data.xpos[bid][2]), "steps": steps}


def measure_collision_visual_offset(model, data=None) -> float:
    """Distance between the collision and visual AABB centroids, in visual diagonals.

    Uses `geom_rbound` rather than exact mesh extents: it is what MuJoCo already
    computed, it is defined for every geom type including meshes, and the
    quantity being gated is gross displacement, not a tight bound.
    """
    import mujoco

    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    lo = {True: np.full(3, np.inf), False: np.full(3, np.inf)}
    hi = {True: np.full(3, -np.inf), False: np.full(3, -np.inf)}
    for g in range(model.ngeom):
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        pos = np.asarray(data.geom_xpos[g], dtype=float)
        r = float(model.geom_rbound[g]) or float(np.linalg.norm(model.geom_size[g]))
        k = bool(int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))
        lo[k] = np.minimum(lo[k], pos - r)
        hi[k] = np.maximum(hi[k], pos + r)
    if not np.isfinite(lo[True]).all() or not np.isfinite(lo[False]).all():
        raise ValueError("model lacks either collidable or visual geometry")
    diag = float(np.linalg.norm(hi[False] - lo[False]))
    if diag <= 0:
        raise ValueError("visual geometry has zero extent")
    c_col = (lo[True] + hi[True]) / 2.0
    c_vis = (lo[False] + hi[False]) / 2.0
    return float(np.linalg.norm(c_col - c_vis)) / diag


def measure_static_drift(model, body_name: str, steps: Optional[int] = None) -> float:
    """Horizontal displacement of a body already at rest on a level plane.

    This is the noise floor `friction_slide_threshold_m` is set against. It is
    measured, not assumed: solver drift at rest is what a "did not slide" verdict
    has to be distinguishable from.
    """
    import mujoco

    steps = int(steps if steps is not None else _t("settle_steps"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    p0 = np.array(model.body_pos[bid][:2], dtype=float)
    p1 = np.array(data.xpos[bid][:2], dtype=float)
    return float(np.linalg.norm(p1 - p0))


def measure_incline_slide(model_builder, mu: float, steps: Optional[int] = None
                          ) -> Tuple[float, float]:
    """(displacement below atan(mu), displacement above atan(mu)).

    `model_builder(theta_rad)` must return a compiled model with the plane (or
    equivalently gravity) tilted by theta and the object resting on it.
    """
    import mujoco

    steps = int(steps if steps is not None else _t("settle_steps"))
    margin = math.radians(_t("friction_incline_margin_deg"))
    theta = math.atan(mu)
    out = []
    for th in (theta - margin, theta + margin):
        model, body = model_builder(th)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        # Settle FIRST and throw the transient away. Measured 2026-08-19: a cube
        # dropped from 0.1 mm above the plane travels 9.8 mm downslope while it
        # lands, which is twice the slide threshold -- so a probe that starts
        # measuring at t=0 reports "slid" for an object that is not sliding.
        # The criterion is steady-state motion, so the window has to start after
        # the object is on the surface.
        for _ in range(steps):
            mujoco.mj_step(model, data)
        start = np.array(data.xpos[bid], dtype=float).copy()
        for _ in range(steps):
            mujoco.mj_step(model, data)
        out.append(float(np.linalg.norm(np.array(data.xpos[bid], dtype=float) - start)))
    return out[0], out[1]


# ==========================================================================
# the whole set
# ==========================================================================

GATE_FUNCS = {
    "watertight": gate_watertight,
    "scale": gate_scale,
    "frame": gate_frame,
    "coacd": gate_coacd,
    "collision": gate_collision,
    "mass": gate_mass,
    "friction": gate_friction,
    "render": gate_render,
}

assert tuple(sorted(GATE_FUNCS)) == tuple(sorted(REQUIRED_GATES)), (
    "GATE_FUNCS and ingest_contracts.REQUIRED_GATES disagree: a gate that exists "
    "in one and not the other is a gate the contract does not require or a "
    "requirement nothing implements")

assert_gate_suite_frozen()
