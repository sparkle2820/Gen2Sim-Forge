#!/usr/bin/env python3
"""No new model may reach a physics engine through an XML round trip.

`get_xml()` + `from_xml_string()` goes through `mj_saveLastXML`, which DROPS the
compiler's `inertiagrouprange`.  Recompiling without it derives body inertia from
EVERY geom group -- visual meshes included -- instead of only the collision
group.  Measured 2026-08-26 against the model `OffScreenRenderEnv` hands the CPU
evaluation:

    libero_10/6 (LIVING_ROOM)   53.63 kg -> 96.84 kg   (1.81x)
    libero_10/2 (KITCHEN)      358.21 kg -> 426.93 kg  (1.19x)

Every other model field matched, nothing raised and nothing logged, so the MJWarp
arm was quietly a different physical problem from the CPU arm for an unknown
length of time.  Correcting it recovered +10.2 pp on libero_10.

The sanctioned call is `warp_vec_env.compiled_model_copy`.

This test is a scanner rather than a runtime guard on purpose: at the moment a
model is handed to `WarpVecEnv` there is no oracle to compare it against, so the
defect cannot be detected from inside.  It can only be prevented at the call
site.  Each surviving round trip is listed below WITH ITS REASON -- a new one
fails this test until someone classifies it, which is the point.
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import (  # noqa: E402
    setup as _modpath_setup,
    find_module as _find,
    all_module_files as _all_module_files,
)
_modpath_setup()

# Round trips that are correct as they stand.  Keyed by file, valued by why.
#
# Rendering-only consumers are safe: mass and inertia never reach the rasteriser.
# Asset tooling is safe *by construction*: it compiles XML it has deliberately
# modified, so the round trip is the operation, not an accident.
ALLOWED = {
    # --- rendering / metadata only, no physics consumes the model -------------
    "collect_mjwarp_vision_pairs.py": "renderer + nq/nv width only; no dynamics",
    "measure_render_mae.py": "render comparison only",
    "diagnose_render_gap.py": "render comparison, and deliberately mutates the model",
    # --- deliberately non-stock envs ----------------------------------------
    "cpu_oracle.py": "documented: returns an intentionally NON-stock task env",
    # --- asset tooling: compiling modified XML IS the operation ---------------
    "warp_collision_simplify.py": "compiles the simplified XML it just built",
    "mjcf_coacd_candidate.py": "compiles a CoACD candidate XML it just built",
    "coacd_hull_cap_autopilot.py": "compiles a hull-cap candidate XML it just built",
    # --- controlled comparisons that feed BOTH sides the same model ----------
    "diagnose_cpu_mjwarp_trajectory.py": (
        "shares one XML across CPU and MJWarp so the only variable is the "
        "engine; both sides inherit the same inflation, so the comparison stays "
        "internally valid -- but its absolute numbers are not production numbers"
    ),
    # --- benchmarks: throughput, not fidelity --------------------------------
    "profile_mjwarp_collision_bodies.py": "collision-count profiling, not a score",
    # --- this file and the module that documents the rule --------------------
    "warp_vec_env.py": "documents the rule in comments; uses compiled_model_copy",
    "test_no_xml_roundtrip_into_simulation.py": "this scanner",
    "test_libero_model_masses.py": "pins the defect itself",
    # RLDS 语料生成：`substeps=1`，只 set_state + render，**从不步进物理**，
    # 所以质量/惯量不进入产物；图像不受 body_mass 影响。仍改用 helper 是为了
    # 一致，但既有数据**没有被灌水污染，不需要重新生成**。
    "build_mjwarp_demo_dataset.py": "renders from written-in state; never steps physics",
    # --- tests compiling a literal MJCF fixture ------------------------------
    # These build a model from a hand-written XML constant, not from a compiled
    # model's `get_xml()`, so there is no `inertiagrouprange` to lose.
    "test_mjcf_collision_audit.py": "compiles a literal MJCF fixture",
    "test_mjwarp_compatibility.py": "compiles a literal MJCF fixture",
    "test_warp_osc_adapter.py": "compiles a literal MJCF fixture",
    "test_warp_flow_observation.py": "reset_from_xml_string on a CPU reference env",
    "s0_gsplat_alignment.py": "compiles literal calibration_xml(), never a saved compiled model",
    "stage1a_conditioning.py": "depth-convention probe compiles its literal box/camera XML",
    "grasp_harness.py": "compiles build_scene/template XML with explicit object inertials",
    "test_grasp_harness.py": "compiles the grasp harness's literal build_scene fixture",
}

# Files still carrying an unclassified round trip that DOES feed simulation.
# Listed explicitly so the debt is visible rather than silently tolerated.
KNOWN_UNFIXED = {
    "flow_mjwarp_frozen_eval.py": (
        "Flow lane: torque_model and the CPU checker are rebuilt from XML, so "
        "that lane's CPU oracle also carries inflated mass. Not on the TurboVLA "
        "evaluation path; fix before trusting Flow-lane absolute numbers."
    ),
    "diagnose_observation_action_gap.py": "builds warp_model from XML",
    "diagnose_mjwarp_batch_consistency.py": "builds a model from XML",
}

PATTERN = re.compile(r"from_xml_string")


def _scan() -> dict:
    hits = {}
    for _path in _all_module_files():
        name = os.path.basename(_path)
        if not name.endswith(".py"):
            continue
        with open(_path, encoding="utf-8") as handle:
            lines = handle.readlines()
        found = [
            i + 1 for i, line in enumerate(lines)
            if PATTERN.search(line) and not line.lstrip().startswith("#")
        ]
        if found:
            hits[name] = found
    return hits


def test_every_xml_round_trip_is_classified():
    """A new round trip must be classified before it can land."""
    hits = _scan()
    unclassified = {
        name: lines for name, lines in hits.items()
        if name not in ALLOWED and name not in KNOWN_UNFIXED
    }
    assert not unclassified, (
        "unclassified get_xml/from_xml_string round trip(s): "
        + "; ".join(f"{n}:{ls}" for n, ls in unclassified.items())
        + ". If the model feeds a physics engine, use "
        "`warp_vec_env.compiled_model_copy` instead -- the round trip drops "
        "`inertiagrouprange` and inflates body mass by up to 1.81x. If it does "
        "not (rendering, metadata, or compiling XML you just modified), add it "
        "to ALLOWED with the reason."
    )


def test_the_sanctioned_helper_exists_and_avoids_xml():
    """The rule is only enforceable while the alternative exists."""
    src = open(_find("warp_vec_env.py"), encoding="utf-8").read()
    assert "def compiled_model_copy(" in src
    body = src[src.index("def compiled_model_copy("):]
    body = body[: body.index("\ndef ", 1)]
    assert "deepcopy" in body
    assert "from_xml_string" not in body.replace("`get_xml()` + `from_xml_string()`", "")


def test_the_training_data_builder_does_not_round_trip():
    """`build_mjwarp_demo_dataset` produces RLDS training data.

    Trajectories recorded under inflated mass are a different physical problem
    from the CPU oracle's, so this one mattered even more than the evaluation
    path.
    """
    src = open(_find("build_mjwarp_demo_dataset.py"), encoding="utf-8").read()
    assert "compiled_model_copy(" in src
    live = [
        line for line in src.splitlines()
        if "from_xml_string" in line and not line.lstrip().startswith("#")
    ]
    assert not live, f"still round-tripping: {live}"


def test_known_unfixed_list_does_not_grow_silently():
    """The debt list is a ratchet: shrinking is fine, growing needs a decision."""
    hits = _scan()
    still_present = {n for n in KNOWN_UNFIXED if n in hits}
    assert still_present <= set(KNOWN_UNFIXED)
    # If a file was fixed, drop it from KNOWN_UNFIXED so the list stays honest.
    stale = set(KNOWN_UNFIXED) - set(hits)
    assert not stale, (
        f"these no longer round-trip and should leave KNOWN_UNFIXED: {sorted(stale)}"
    )
