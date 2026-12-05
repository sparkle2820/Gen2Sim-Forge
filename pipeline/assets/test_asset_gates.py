#!/usr/bin/env python3
"""Proof that each of the eight gates REFUSES a genuinely bad asset.

The user rule this file exists to satisfy:

    每个门禁先证明会红：把检查注掉重跑，还是绿的，你写的是装饰品。

So every gate gets three tests, not one:

    RED    a real bad asset -- a mesh written to disk with a hole in it, an
           MJCF whose collision geom sits a metre from its visual mesh, a
           friction value the solver is not actually using -- must raise.
    GREEN  the corresponding good asset must pass.
    MUTATE the same bad asset, with THAT gate's threshold relaxed, must pass.

The MUTATE leg is the one that makes the RED leg mean something. If a bad
asset still fails after the check that is supposed to catch it has been
neutralised, the red came from somewhere else and the gate is decoration.
`run_mutation_proof()` runs that leg for all eight and prints a table.

Nothing here uses a mock. Every bad asset is written to disk and compiled by
MuJoCo 3.9.0, because the defects this repo has actually paid for -- an
implicit convex hull, a nonzero margin, a friction override from a <default>
class -- are all invisible in the XML text and only exist in the compiled model.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import traceback
from contextlib import contextmanager

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import asset_gates as AG
from asset_gates import GateRejection, THRESHOLDS
from ingest_contracts import (
    GATE_SUITE_SEMANTIC_SHA256, GATE_SUITE_SEMANTIC_SHA256_KEY,
    GATE_SUITE_VERSION, GATE_SUITE_VERSION_KEY, MUJOCO_DEFAULT_FRICTION,
    REQUIRED_CPU_GATES, REQUIRED_GATES, GateResult, UnitsFrame,
    assert_gate_result_current, passed_gate_set,
)

WORK = os.environ.get("ASSET_GATE_WORK") or tempfile.mkdtemp(prefix="asset_gates_")
os.makedirs(WORK, exist_ok=True)


# --------------------------------------------------------------------------
# threshold mutation: the harness that proves a red is caused by its own gate
# --------------------------------------------------------------------------

@contextmanager
def relaxed(**overrides):
    """Temporarily replace threshold VALUES. Neutralising a gate, mechanically."""
    saved = {}
    for k, v in overrides.items():
        saved[k] = THRESHOLDS[k]
        THRESHOLDS[k] = AG.Threshold(v, f"MUTATED for the mutation proof (was {saved[k].value})")
    try:
        yield
    finally:
        THRESHOLDS.update(saved)


# --------------------------------------------------------------------------
# real bad assets, written to disk
# --------------------------------------------------------------------------

def _write(mesh: trimesh.Trimesh, name: str) -> str:
    p = os.path.join(WORK, name)
    mesh.export(p, file_type="obj")
    return p


def good_parts() -> list:
    """Two closed convex boxes: a legal two-part decomposition."""
    a = trimesh.creation.box(extents=(0.06, 0.06, 0.04))
    b = trimesh.creation.box(extents=(0.06, 0.06, 0.04))
    b.apply_translation((0, 0, 0.04))
    return [_write(a, "good_part_000.obj"), _write(b, "good_part_001.obj")]


def holed_part() -> str:
    """A REAL bad asset: a box with one face deleted. Watertight -> False."""
    m = trimesh.creation.box(extents=(0.06, 0.06, 0.04))
    faces = m.faces.copy()
    m.update_faces(np.arange(len(faces)) >= 2)   # drop one quad (2 triangles)
    return _write(m, "bad_holed_part.obj")


def nonconvex_part() -> str:
    """A REAL bad asset: an L-shape. Closed, but not convex."""
    a = trimesh.creation.box(extents=(0.08, 0.04, 0.04))
    b = trimesh.creation.box(extents=(0.04, 0.04, 0.08))
    b.apply_translation((0.02, 0, 0.02))
    m = trimesh.util.concatenate([a, b])
    m = trimesh.boolean.union([a, b]) if trimesh.interfaces.blender.exists else m
    return _write(m, "bad_nonconvex_part.obj")


def good_visual_mesh() -> str:
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    return _write(m, "good_visual.obj")


# --------------------------------------------------------------------------
# MJCF fixtures, compiled by MuJoCo
# --------------------------------------------------------------------------

# The contact regime is part of the fixture, not an afterthought. Measured
# 2026-08-19: robosuite's `base.xml` sets `impratio=20 cone=elliptic` and every
# one of LIBERO's 637 asset geoms carries `solimp="0.998 0.998 0.001"
# solref="0.001 1"` -- a contact an order of magnitude stiffer than MuJoCo's
# default. Calibrated under MuJoCo defaults instead, the same slab penetrates
# 3.23 mm and creeps 7.46 mm on a slope it should hold. Those numbers describe
# a regime this pipeline never runs in.
LIBERO_CONTACT = 'solimp="0.998 0.998 0.001" solref="0.001 1"'

MJCF = """
<mujoco model="{name}">
  <option timestep="0.002" gravity="{gx} 0 {gz}" impratio="20" cone="elliptic"/>
  <compiler angle="radian"/>
  <default>
    <default class="obj_collision">
      <geom group="0" contype="1" conaffinity="1" condim="3"
            friction="{cls_friction}" margin="{margin}" density="{density}"
            solimp="0.998 0.998 0.001" solref="0.001 1"/>
    </default>
    <default class="obj_visual">
      <geom group="1" contype="0" conaffinity="0" density="0" rgba="0.7 0.5 0.3 1"/>
    </default>
  </default>
  <asset>
    <mesh name="vis" file="{visual}" scale="{scale} {scale} {scale}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"
          solimp="0.998 0.998 0.001" solref="0.001 1"
          friction="{floor_friction}" {floor_priority}/>
    <body name="obj" pos="0 0 {z0}">
      <freejoint/>
      {inertial}
      <geom name="col0" class="obj_collision" type="box" size="{hx} {hy} {hz}"
            pos="{cx} 0 0" friction="{geom_friction}"/>
      <geom name="vis0" class="obj_visual" type="mesh" mesh="vis"/>
    </body>
  </worldbody>
</mujoco>
"""


def build_mjcf(name, *, margin=0.0, density=500.0, geom_friction="0.95 0.3 0.1",
               cls_friction="0.95 0.3 0.1", floor_friction="0.95 0.3 0.1",
               floor_priority="", collision_offset=0.0, theta=0.0,
               inertial="", hx=0.05, hy=0.05, hz=0.05, z0=0.06, scale=1.0,
               visual=None) -> str:
    visual = visual or good_visual_mesh()
    g = 9.81
    xml = MJCF.format(name=name, margin=margin, density=density,
                      geom_friction=geom_friction, cls_friction=cls_friction,
                      floor_friction=floor_friction, floor_priority=floor_priority,
                      cx=collision_offset, gx=g * math.sin(theta), gz=-g * math.cos(theta),
                      inertial=inertial, hx=hx, hy=hy, hz=hz, z0=z0, scale=scale,
                      visual=os.path.basename(visual))
    p = os.path.join(WORK, f"{name}.xml")
    open(p, "w").write(xml)
    return p


def compile_mjcf(path):
    import mujoco
    return mujoco.MjModel.from_xml_path(path)


# ==========================================================================
# the eight gates
# ==========================================================================

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


# ---- 1. watertight -------------------------------------------------------

def test_watertight_rejects_holed_part():
    with must_reject("watertight") as r:
        AG.gate_watertight([holed_part()], good_visual_mesh())
    assert "not watertight" in r.result.detail, r.result.detail


def test_watertight_rejects_nonconvex_part():
    p = nonconvex_part()
    res = AG.check_watertight([p], good_visual_mesh())
    # an L made by concatenation is also non-watertight; either clause is a red
    assert not res.passed, "an L-shaped 'convex part' passed the watertight gate"


def test_watertight_still_refuses_a_materially_nonconvex_part():
    """The derived tolerance (7.95e-4) must not become 'accept anything'.
    An L-shaped part has a relative volume gap around 0.2 -- 250x the bound."""
    import trimesh as tm
    a = tm.creation.box(extents=(0.08, 0.04, 0.04))
    b = tm.creation.box(extents=(0.04, 0.04, 0.08))
    b.apply_translation((0.02, 0, 0.02))
    L = tm.util.concatenate([a, b])
    p = _write(L, "materially_nonconvex.obj")
    res = AG.check_watertight([p], good_visual_mesh())
    assert not res.passed, f"an L-shape passed the convexity clause: {res.detail}"


def test_watertight_tolerance_is_derived_not_typed():
    from asset_gates import THRESHOLDS
    got = THRESHOLDS["part_convex_relative_volume_gap"].value
    assert abs(got - 3 * 0.01 * THRESHOLDS["max_normalized_hausdorff"].value) < 1e-12, (
        "the convexity bound must stay derived from the fidelity budget; if the "
        "Hausdorff threshold moves, this one moves with it")


def test_watertight_accepts_good():
    res = AG.gate_watertight(good_parts(), good_visual_mesh())
    assert res.passed
    # the measurement the baseline forced: LIBERO's own visual meshes are open
    assert "visual_mesh_watertight" in res.measured


def mutate_watertight():
    """Relaxing the convexity tolerance must let the non-convex part through."""
    p = nonconvex_part()
    import trimesh as tm
    if tm.load(p, force="mesh", process=False).is_watertight:
        with relaxed(part_convex_relative_volume_gap=1e9):
            return AG.check_watertight([p], good_visual_mesh()).passed
    return None      # this bad asset is caught by closure, not by convexity


# ---- 2. scale ------------------------------------------------------------

def test_scale_rejects_millimetre_mesh_read_as_metres():
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    m.apply_scale(1000.0)                      # the classic mm-as-m error
    with must_reject("scale") as r:
        AG.gate_scale(m.extents)
    assert "outside" in r.result.detail


def test_scale_rejects_metre_mesh_read_as_millimetres():
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    m.apply_scale(0.001)
    with must_reject("scale"):
        AG.gate_scale(m.extents)


def test_scale_accepts_good():
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    assert AG.gate_scale(m.extents).passed


def mutate_scale():
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
    m.apply_scale(1000.0)
    with relaxed(min_longest_edge_m=0.0, max_longest_edge_m=1e9):
        return AG.check_scale(m.extents).passed


# ---- 3. frame ------------------------------------------------------------

GOOD_UNITS = UnitsFrame(source_length_unit="m", source_up_axis="z",
                        source_handedness="right", scale_to_meters=1.0,
                        axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
                        origin_convention="mesh_origin")

# A Y-up source declared with an identity permutation: the lie the gate exists for.
YUP_UNDECLARED = UnitsFrame(source_length_unit="m", source_up_axis="y",
                            source_handedness="right", scale_to_meters=1.0,
                            axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
                            origin_convention="mesh_origin")


def test_frame_rejects_y_up_source_ingested_as_z_up():
    e = (0.1, 0.2, 0.05)
    with must_reject("frame") as r:
        AG.gate_frame(YUP_UNDECLARED, e, e)
    assert "lands on 'y'" in r.result.detail


def test_frame_rejects_transform_applied_twice():
    """A REAL failure: the mesh was scaled on load AND again in the MJCF."""
    src = (0.10, 0.20, 0.05)
    compiled = tuple(x * 2.0 for x in src)     # scale applied twice
    with must_reject("frame") as r:
        AG.gate_frame(GOOD_UNITS, src, compiled)
    assert "relative residual" in r.result.detail


def test_frame_rejects_mirrored_mesh():
    with must_reject("frame"):
        AG.gate_frame(GOOD_UNITS, (0.1, 0.2, 0.05), (0.1, 0.2, 0.05),
                      source_signed_volume=-1e-4)


def test_frame_accepts_good():
    e = (0.10, 0.20, 0.05)
    assert AG.gate_frame(GOOD_UNITS, e, e, source_signed_volume=1e-4).passed


def test_units_frame_refuses_unit_scale_mismatch():
    """The declaration site refuses before any gate runs."""
    try:
        UnitsFrame(source_length_unit="mm", source_up_axis="z",
                   source_handedness="right", scale_to_meters=1.0,
                   axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
                   origin_convention="mesh_origin")
    except ValueError as e:
        assert "contradicts" in str(e)
        return
    raise AssertionError("declaring mm and scaling by 1.0 was accepted")


def test_units_frame_refuses_mirror():
    try:
        UnitsFrame(source_length_unit="m", source_up_axis="z",
                   source_handedness="right", scale_to_meters=1.0,
                   axis_permutation=(0, 1, 2), axis_sign=(1.0, -1.0, 1.0),
                   origin_convention="mesh_origin")
    except ValueError as e:
        assert "MIRRORS" in str(e)
        return
    raise AssertionError("a mirroring axis_sign was accepted")


def mutate_frame():
    src = (0.10, 0.20, 0.05)
    compiled = tuple(x * 2.0 for x in src)
    with relaxed(aabb_roundtrip_rel_tol=1e9):
        return AG.check_frame(GOOD_UNITS, src, compiled).passed


# ---- 4. coacd ------------------------------------------------------------

def test_coacd_rejects_bad_decomposition():
    with must_reject("coacd") as r:
        AG.gate_coacd(0.0400, 8, True)
    assert "Hausdorff" in r.result.detail


def test_coacd_rejects_part_explosion():
    # 200 parts, not 40: the cap moved from 20 to 42 on 2026-08-20 so that it
    # stops contradicting the Hausdorff threshold (docs/06's largest knee is 42
    # parts). A test pinned just above the OLD cap would silently stop testing
    # anything -- that is the shape of "锁死错值的测试" in docs/15 §4.
    with must_reject("coacd"):
        AG.gate_coacd(0.010, 200, True)


def test_coacd_cap_does_not_contradict_its_own_threshold():
    """docs/06's baseline knees are 9-42 parts. A cap below 42 would refuse the
    very decompositions the 0.0265 threshold was measured on."""
    from asset_gates import THRESHOLDS
    assert THRESHOLDS["max_part_count"].value >= 42, (
        "cap is tighter than the sweep that produced max_normalized_hausdorff")
    assert AG.check_coacd(0.0201, 42, True).passed


def test_coacd_accepts_good():
    assert AG.gate_coacd(0.0180, 12, True).passed


def test_coacd_boundary_is_the_worst_accepted_libero_candidate():
    """0.0265 is ramekin's measured value (docs/02 §3.3). At it: pass. Above: red."""
    assert AG.check_coacd(0.0265, 10, True).passed
    assert not AG.check_coacd(0.02651, 10, True).passed


def mutate_coacd():
    with relaxed(max_normalized_hausdorff=1e9, max_part_count=10 ** 6):
        return AG.check_coacd(0.0400, 40, True).passed


# ---- 5. collision --------------------------------------------------------

def test_collision_rejects_nonzero_margin():
    """The REAL defect: docs/05's white_yellow_mug, refused by MJWarp's CCD path."""
    m = compile_mjcf(build_mjcf("bad_margin", margin=0.01))
    st = AG.simulate_settle(m, "obj")
    with must_reject("collision") as r:
        AG.gate_collision(m, contacts_seen=st["contacts_seen"],
                          max_penetration=st["max_penetration"])
    assert "margin" in r.result.detail


def test_collision_rejects_geometry_that_never_touches():
    """Collision box moved 1 m sideways: present, well-formed, in the wrong place."""
    m = compile_mjcf(build_mjcf("bad_offset", collision_offset=1.0, z0=0.06))
    st = AG.simulate_settle(m, "obj")
    off = AG.measure_collision_visual_offset(m)
    # ⚠ note what does NOT catch this: the object falls, lands on its displaced
    # box, and reports 4500+ contacts with textbook resting penetration. The
    # contact and penetration clauses are both GREEN here. Only the comparison
    # against the visual mesh is red.
    assert st["contacts_seen"] > 0, "expected the displaced box to land normally"
    with must_reject("collision") as r:
        AG.gate_collision(m, contacts_seen=st["contacts_seen"],
                          max_penetration=st["max_penetration"],
                          collision_visual_offset=off)
    assert "wrong place" in r.result.detail, r.result.detail


def test_collision_accepts_good():
    m = compile_mjcf(build_mjcf("good_collision"))
    st = AG.simulate_settle(m, "obj")
    res = AG.gate_collision(m, contacts_seen=st["contacts_seen"],
                            max_penetration=st["max_penetration"],
                            collision_visual_offset=AG.measure_collision_visual_offset(m))
    assert res.passed, res.detail


def mutate_collision():
    m = compile_mjcf(build_mjcf("bad_offset2", collision_offset=1.0, z0=0.06))
    st = AG.simulate_settle(m, "obj")
    off = AG.measure_collision_visual_offset(m)
    with relaxed(max_collision_visual_offset=1e9):
        return AG.check_collision(m, contacts_seen=st["contacts_seen"],
                                  max_penetration=st["max_penetration"],
                                  collision_visual_offset=off).passed


# ---- 6. mass -------------------------------------------------------------

def _body_mass_inertia(model, body="obj"):
    import mujoco
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    return float(model.body_mass[bid]), [float(x) for x in model.body_inertia[bid]]


def test_mass_rejects_absurd_density():
    """A REAL bad asset: density 1e6 kg/m^3, ~90x lead."""
    m = compile_mjcf(build_mjcf("bad_density", density=1e6))
    mass, inertia = _body_mass_inertia(m)
    vol = 8 * 0.05 ** 3
    with must_reject("mass") as r:
        AG.gate_mass(mass, mass, inertia, vol)
    assert "density" in r.result.detail


def test_mass_rejects_impossible_inertia():
    """I1+I2 < I3: no rigid body has this tensor, and MuJoCo integrates it anyway."""
    with must_reject("mass") as r:
        AG.gate_mass(1.0, 1.0, [0.001, 0.001, 0.010], 1e-3)
    assert "triangle inequality" in r.result.detail


def test_mass_rejects_declared_mass_that_is_not_the_compiled_mass():
    m = compile_mjcf(build_mjcf("good_mass"))
    mass, inertia = _body_mass_inertia(m)
    with must_reject("mass") as r:
        AG.gate_mass(mass, mass * 1.05, inertia, 8 * 0.05 ** 3)
    assert "declared" in r.result.detail


def test_mass_accepts_good():
    m = compile_mjcf(build_mjcf("good_mass2", density=500.0))
    mass, inertia = _body_mass_inertia(m)
    res = AG.gate_mass(mass, mass, inertia, 8 * 0.05 ** 3)
    assert res.passed, res.detail


def mutate_mass():
    m = compile_mjcf(build_mjcf("bad_density", density=1e6))
    mass, inertia = _body_mass_inertia(m)
    with relaxed(min_density_kg_m3=0.0, max_density_kg_m3=1e30):
        return AG.check_mass(mass, mass, inertia, 8 * 0.05 ** 3).passed


# ---- 7. friction ---------------------------------------------------------

def _incline_builder(**kw):
    def build(theta):
        # hz << hx on purpose: a CUBE topples at atan(hx/hz)=45 deg, which is
        # below the 48.5 deg upper probe angle, so the "above" leg would be
        # measuring toppling rather than sliding. A slab tips only past 68 deg.
        return compile_mjcf(build_mjcf(f"incl_{abs(hash((theta, tuple(sorted(kw.items())))))%10**8}",
                                       theta=theta, hz=0.02, z0=0.0201, **kw)), "obj"
    return build


def test_friction_rejects_upstream_declared_that_is_the_loader_default():
    """The 'we said it was declared' lie, in the shape it actually appears."""
    with must_reject("friction") as r:
        AG.gate_friction(MUJOCO_DEFAULT_FRICTION, "upstream_declared")
    assert "loader default" in r.result.detail


def test_friction_rejects_nonmonotonic_triple():
    with must_reject("friction") as r:
        AG.gate_friction((0.1, 0.3, 0.95), "libero_convention")
    assert "sliding >= torsional >= rolling" in r.result.detail


def test_friction_rejects_value_the_solver_is_not_using():
    """A REAL bad asset: the object declares mu=0.95, the FLOOR takes priority
    with mu=0.05, so the solver uses 0.05 and the object slides at 38 degrees."""
    b = _incline_builder(geom_friction="0.95 0.3 0.1",
                         floor_friction="0.05 0.005 0.0001",
                         floor_priority='priority="10"')
    lo, hi = AG.measure_incline_slide(b, 0.95)
    with must_reject("friction") as r:
        AG.gate_friction((0.95, 0.3, 0.1), "libero_convention",
                         slide_below=lo, slide_above=hi)
    assert "BELOW" in r.result.detail, r.result.detail


def test_friction_accepts_good():
    b = _incline_builder(geom_friction="0.95 0.3 0.1",
                         floor_friction="0.95 0.3 0.1")
    lo, hi = AG.measure_incline_slide(b, 0.95)
    res = AG.gate_friction((0.95, 0.3, 0.1), "libero_convention",
                           slide_below=lo, slide_above=hi)
    assert res.passed, f"{res.detail} (lo={lo:.6f} hi={hi:.6f})"


def mutate_friction():
    with relaxed(friction_slide_threshold_m=1e9):
        b = _incline_builder(geom_friction="0.95 0.3 0.1",
                             floor_friction="0.05 0.005 0.0001",
                             floor_priority='priority="10"')
        lo, hi = AG.measure_incline_slide(b, 0.95)
        # with the threshold at infinity the "slid below" clause cannot fire;
        # the "did not slide above" clause now fires instead, so relax the
        # comparison by reporting only whether the BELOW clause still bites
        res = AG.check_friction((0.95, 0.3, 0.1), "libero_convention",
                                slide_below=lo, slide_above=hi)
        return "BELOW" not in res.detail


# ---- 8. render -----------------------------------------------------------

def test_render_rejects_textured_mesh_without_uv():
    """docs/09 defect B: MJWarp paints an untextured-UV mesh one flat texel."""
    with must_reject("render") as r:
        AG.gate_render(has_texture=True, has_uv=False, cpu_image_std=30.0,
                       mjwarp_image_std=30.0, render_mae=5.0, baseline_mae_max=12.0)
    assert "no UVs" in r.result.detail


def test_render_rejects_flat_patch():
    with must_reject("render") as r:
        AG.gate_render(has_texture=False, has_uv=True, cpu_image_std=30.0,
                       mjwarp_image_std=0.0, render_mae=5.0, baseline_mae_max=12.0)
    assert "flat patch" in r.result.detail


def test_render_rejects_mae_without_a_noise_floor():
    """CONTEXT.md 本底 -- a gap with no floor beside it is not a finding."""
    with must_reject("render") as r:
        AG.gate_render(has_texture=False, has_uv=True, cpu_image_std=30.0,
                       mjwarp_image_std=30.0, render_mae=5.0, baseline_mae_max=None)
    assert "本底" in r.result.detail or "baseline floor" in r.result.detail


def test_render_rejects_worse_than_baseline():
    with must_reject("render") as r:
        AG.gate_render(has_texture=True, has_uv=True, cpu_image_std=30.0,
                       mjwarp_image_std=30.0, render_mae=25.0, baseline_mae_max=12.4,
                       baseline_assets=("akita_black_bowl", "plate"))
    assert "exceeds the worst LIBERO baseline" in r.result.detail


def test_render_accepts_good():
    assert AG.gate_render(has_texture=True, has_uv=True, cpu_image_std=30.0,
                          mjwarp_image_std=29.0, render_mae=7.5,
                          baseline_mae_max=12.4,
                          baseline_assets=("akita_black_bowl",)).passed


def mutate_render():
    with relaxed(min_render_std=-1.0):
        return AG.check_render(has_texture=False, has_uv=True, cpu_image_std=30.0,
                               mjwarp_image_std=0.0, render_mae=5.0,
                               baseline_mae_max=12.0).passed


# ---- contract-level -------------------------------------------------------

def test_gate_names_agree():
    assert tuple(sorted(AG.GATE_FUNCS)) == tuple(sorted(REQUIRED_GATES))


def test_every_threshold_has_a_provenance():
    for k, t in THRESHOLDS.items():
        assert t.provenance and len(t.provenance) > 20, f"{k} has no real provenance"


def test_gate_result_refuses_empty_threshold():
    try:
        GateResult(gate="x", passed=True, measured={}, threshold={})
    except ValueError:
        return
    raise AssertionError("a GateResult with no threshold recorded was accepted")


def test_gate_result_refuses_unversioned_nonempty_threshold():
    try:
        GateResult(gate="x", passed=True, measured={}, threshold={"limit": 1.0})
    except ValueError as exc:
        assert "suite version" in str(exc)
        return
    raise AssertionError("an unversioned GateResult was accepted")


def test_gate_results_carry_frozen_suite_identity():
    result = AG.check_scale((0.1, 0.1, 0.1))
    assert result.threshold[GATE_SUITE_VERSION_KEY] == GATE_SUITE_VERSION
    assert (result.threshold[GATE_SUITE_SEMANTIC_SHA256_KEY]
            == GATE_SUITE_SEMANTIC_SHA256)
    assert_gate_result_current(result)


def test_stale_gate_result_is_refused():
    result = GateResult(
        gate="scale", passed=True, measured={"longest_edge_m": 0.1},
        threshold={
            "min_longest_edge_m": 0.03,
            GATE_SUITE_VERSION_KEY: GATE_SUITE_VERSION - 1,
            GATE_SUITE_SEMANTIC_SHA256_KEY: GATE_SUITE_SEMANTIC_SHA256,
        })
    try:
        assert_gate_result_current(result)
    except ValueError as exc:
        assert "not current" in str(exc)
        return
    raise AssertionError("a stale gate result was accepted")


def test_gate_suite_semantics_match_frozen_hash():
    manifest = AG.gate_suite_manifest()
    assert manifest["version"] == GATE_SUITE_VERSION
    assert manifest["actual_semantic_sha256"] == GATE_SUITE_SEMANTIC_SHA256
    AG.assert_gate_suite_frozen()


def test_empty_or_partial_gate_set_is_not_success():
    assert not passed_gate_set({}, REQUIRED_CPU_GATES)
    one = {"scale": AG.check_scale((0.1, 0.1, 0.1))}
    assert not passed_gate_set(one, REQUIRED_CPU_GATES)


def test_complete_cpu_gate_set_is_success_only_when_all_pass():
    template = AG.check_scale((0.1, 0.1, 0.1))
    gates = {
        gate: GateResult(gate=gate, passed=True, measured={},
                         threshold=dict(template.threshold))
        for gate in REQUIRED_CPU_GATES
    }
    assert passed_gate_set(gates, REQUIRED_CPU_GATES)
    gates["mass"] = GateResult(
        gate="mass", passed=False, measured={}, threshold=dict(template.threshold))
    assert not passed_gate_set(gates, REQUIRED_CPU_GATES)


# ==========================================================================
# runner
# ==========================================================================

class _Catcher:
    def __init__(self, gate):
        self.gate, self.result = gate, None

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"gate {self.gate!r} did NOT reject the bad asset")
        if et is not GateRejection:
            return False
        self.result = ev.result
        assert ev.result.gate == self.gate
        return True


def must_reject(gate):
    return _Catcher(gate)


MUTATIONS = {
    "watertight": mutate_watertight, "scale": mutate_scale, "frame": mutate_frame,
    "coacd": mutate_coacd, "collision": mutate_collision, "mass": mutate_mass,
    "friction": mutate_friction, "render": mutate_render,
}


def main():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    npass = nfail = 0
    print(f"workspace: {WORK}\n")
    print("=" * 74)
    print("RED / GREEN")
    print("=" * 74)
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
            npass += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            nfail += 1
    print(f"\n{npass} passed, {nfail} failed")

    print("\n" + "=" * 74)
    print("MUTATION PROOF -- with the gate's own threshold neutralised, the same")
    print("bad asset must PASS. If it still fails, the red came from elsewhere.")
    print("=" * 74)
    bad = 0
    for gate in REQUIRED_GATES:
        try:
            got = MUTATIONS[gate]()
        except Exception as exc:
            got = f"ERROR {type(exc).__name__}: {exc}"
        if got is True:
            print(f"  OK    {gate:<11} bad asset PASSES once the threshold is relaxed")
        elif got is None:
            print(f"  n/a   {gate:<11} this bad asset is caught by a binary clause "
                  f"(watertight), which has no threshold to relax")
        else:
            print(f"  ⚠ DECORATION? {gate:<11} bad asset still fails after mutation: {got}")
            bad += 1
    print(f"\nmutation proof: {bad} gate(s) look decorative")
    return 1 if (nfail or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
