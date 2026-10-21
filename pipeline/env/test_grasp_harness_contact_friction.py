#!/usr/bin/env python3
"""F2 regression: the ``frictionless`` negative must reach the finger-hull contact.

Why this test compiles a model
------------------------------
``frictionless`` lowers only the OBJECT hull's declared friction
(1.2 -> 0.0001).  MuJoCo resolves contact friction element-wise between the two
geoms and, at equal priority, takes the max; the finger declares 1.5, so the
"negative" solved at 1.5 and was indistinguishable from the positive.  Reading
``geom_friction`` or comparing XML strings cannot see that: the pair value only
exists once a contact is generated.  The repo already paid for the string-level
version of this mistake on ``wide_gap``.

What is asserted
----------------
* a real MuJoCo 3.13 model, built by ``grasp_harness.build_scene()`` and driven
  through ``grasp_harness.SETTLE`` / ``grasp_harness.CLOSE`` with the harness's
  own travel, produces live finger-hull contacts;
* the positive solves at 1.5 (object 1.2, finger 1.5, mixed -> 1.5);
* ``frictionless`` now solves at 0.0001, so the negative is not a no-op;
* the mechanism is exactly the hull's ``priority="1"``: deleting that attribute
  from the scene restores 1.5.  That is this file's RED control, and it needs
  no pristine copy and no path outside the repo;
* priority changes only which geom's friction wins: the effective contact
  ``dim``, ``solref`` and ``solimp`` are unchanged, and ``condim`` is still the
  caller's (3 in the frozen sweep);
* a scene with no finger-hull contact returns ERROR, never a friction value;
* the object's floor contact also follows the hull priority.  That is a real
  side effect of the pair rule, asserted here so it cannot surface later as a
  surprise.

Scope: 0.0001 is LOW friction, not zero; ``condim`` stays 3, so only the
sliding component the model integrates is checked.  This is CPU contact
parameter evidence -- not a rollout-behaviour result (F2-H2), not a GPU/MJWarp
result, and not a landing.
"""
from __future__ import annotations

import hashlib
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "env"))

mujoco = pytest.importorskip("mujoco")

import grasp_harness as H  # noqa: E402
from physics_acceptance import ERROR  # noqa: E402

LOW_FRICTION = 1e-4
FINGER_FRICTION = 1.5
#: 60 mm cube, origin at its centre: the minimal fixture this card uses.
_HALF = 0.03
#: the harness must not move mass or inertia to make the contact look right.
INERTIAL = {"com": [0.0, 0.0, 0.0], "mass_kg": 0.15,
            "inertia_diag": [9e-5, 9e-5, 9e-5]}

#: MuJoCo's defaults for the scene (no geom declares solref/solimp).  Both the
#: finger and the hull carry them, which is why priority cannot move the
#: normal-direction solver parameters -- the two candidates are the same.
DEFAULT_SOLREF = [0.02, 1.0]
DEFAULT_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]

_VERTICES = [
    (-_HALF, -_HALF, -_HALF), (-_HALF, _HALF, -_HALF),
    (_HALF, -_HALF, -_HALF), (_HALF, _HALF, -_HALF),
    (-_HALF, -_HALF, _HALF), (-_HALF, _HALF, _HALF),
    (_HALF, -_HALF, _HALF), (_HALF, _HALF, _HALF),
]
_FACES = [
    (0, 1, 2), (1, 3, 2), (4, 6, 5), (5, 6, 7),
    (0, 4, 1), (1, 4, 5), (2, 3, 6), (3, 7, 6),
    (0, 2, 4), (2, 6, 4), (1, 5, 3), (3, 5, 7),
]

MEASURED = "MEASURED"

requires_313 = pytest.mark.skipif(
    not mujoco.__version__.startswith("3.13."),
    reason="contact parameters pinned to the MuJoCo 3.13 CPU oracle "
           "(installed: %s)" % mujoco.__version__)


class Box:
    """The cube as the harness consumes a mesh: vertices, faces and bounds."""

    def __init__(self):
        self.vertices = np.asarray(_VERTICES, dtype=float)
        self.faces = np.asarray(_FACES, dtype=int)
        self.bounds = np.array([self.vertices.min(axis=0),
                                self.vertices.max(axis=0)])


def write_box(dirpath):
    """Write the minimal OBJ under ``dirpath``; return ``(mesh, path)``.

    Written by the test itself (``tmp_path``) so the regression needs no asset
    file, no desktop path and no private snapshot of the harness.
    """
    path = os.path.join(str(dirpath), "box60.obj")
    lines = ["v %.6f %.6f %.6f" % v for v in _VERTICES]
    lines += ["f %d %d %d" % tuple(v + 1 for v in f) for f in _FACES]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return Box(), path


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return write_box(tmp_path_factory.mktemp("f2_contact"))


def _scene(box, variant, condim=3, azimuth_deg=0.0, height_fraction=0.5):
    mesh, path = box
    return H.build_scene(path, [path], mesh, INERTIAL, azimuth_deg,
                         height_fraction, variant, condim)


def _drive(harness, xml, g, close):
    """Settle, then optionally close with the harness's own phase constants.

    This is the settle+close prefix of ``grasp()``: same constants, same travel,
    same control law.  The remaining lift/hold phases are not needed to read the
    contact the negative is about.
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(harness.SETTLE):
        mujoco.mj_step(model, data)
    if close:
        delta = g["open_x"] - g["close_x"]
        act = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
               for n in ("fl", "fr")}
        for t in range(harness.CLOSE):
            f = (t + 1) / harness.CLOSE
            data.ctrl[act["fl"]] = -delta * f
            data.ctrl[act["fr"]] = delta * f
            mujoco.mj_step(model, data)
    return model, data


def _contact_record(model, data):
    names = {i: (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
             for i in range(model.ngeom)}
    fingers = {i for i, n in names.items()
               if n in ("finger_l", "finger_r")}
    hulls = {i for i, n in names.items() if n.startswith("hull")}
    pairs, others = [], []
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        rec = {"a": names[a], "b": names[b],
               "dim": int(c.dim),
               "friction": [float(x) for x in c.friction],
               "solref": [float(x) for x in c.solref],
               "solimp": [float(x) for x in c.solimp],
               "dist_m": float(c.dist)}
        if (a in fingers and b in hulls) or (b in fingers and a in hulls):
            rec["finger"] = names[a] if a in fingers else names[b]
            rec["hull"] = names[b] if a in fingers else names[a]
            pairs.append(rec)
        elif a in hulls or b in hulls:
            # priority is a PAIR rule: the hull's parameters also win contacts
            # with the floor.  Recorded, not hidden, because it changes the
            # frictionless arm beyond the fingers.
            rec["partner"] = names[b] if a in hulls else names[a]
            rec["hull"] = names[a] if a in hulls else names[b]
            others.append(rec)
    return pairs, others


def _record(variant, condim, xml, g, model, data, pairs, others, close):
    gid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
           for n in ("finger_l", "finger_r")}
    hull_ids = [i for i in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
                .startswith("hull")]
    rec = {
        "variant": variant,
        "condim": condim,
        "close": close,
        "mujoco_version": mujoco.__version__,
        "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "scene": {k: g[k] for k in ("width", "open_x", "close_x", "grasp_z",
                                    "lift_to_floor")},
        "ncon_total": int(data.ncon),
        "geom_priority": {
            "finger_l": int(model.geom_priority[gid["finger_l"]]),
            "finger_r": int(model.geom_priority[gid["finger_r"]]),
            "hulls": sorted({int(model.geom_priority[i]) for i in hull_ids}),
        },
        "geom_condim": {
            "finger_l": int(model.geom_condim[gid["finger_l"]]),
            "finger_r": int(model.geom_condim[gid["finger_r"]]),
            "hulls": sorted({int(model.geom_condim[i]) for i in hull_ids}),
        },
        "geom_solver": {
            "finger_solref": [float(x) for x in model.geom_solref[gid["finger_l"]]],
            "finger_solimp": [float(x) for x in model.geom_solimp[gid["finger_l"]]],
            "hull_solref": ([float(x) for x in model.geom_solref[hull_ids[0]]]
                            if hull_ids else []),
            "hull_solimp": ([float(x) for x in model.geom_solimp[hull_ids[0]]]
                            if hull_ids else []),
        },
    }
    if close:
        rec["contacts"] = pairs
        rec["contact_count"] = len(pairs)
        if not pairs:
            rec.update({"verdict": ERROR,
                        "reason": "no finger-hull contact after SETTLE+CLOSE; "
                                  "this check cannot pass on a scene it never "
                                  "touched"})
            return rec
        rec.update({
            "verdict": MEASURED,
            "reason": "",
            "fingers_in_contact": sorted({p["finger"] for p in pairs}),
            "friction_slide": sorted({p["friction"][0] for p in pairs}),
        })
        return rec
    rec["contacts"] = others
    rec["contact_count"] = len(others)
    if not others:
        rec.update({"verdict": ERROR,
                    "reason": "no hull-other contact after SETTLE"})
        return rec
    rec.update({"verdict": MEASURED, "reason": ""})
    return rec


def measure_close_xml(harness, xml, g, condim=3):
    """Compile a given scene and read live finger-hull contacts after CLOSE."""
    model, data = _drive(harness, xml, g, close=True)
    pairs, others = _contact_record(model, data)
    return _record("", condim, xml, g, model, data, pairs, others, close=True)


def measure_close(harness, box, variant, condim=3, azimuth_deg=0.0,
                  height_fraction=0.5):
    xml, g = _scene(box, variant, condim, azimuth_deg, height_fraction)
    model, data = _drive(harness, xml, g, close=True)
    pairs, others = _contact_record(model, data)
    return _record(variant, condim, xml, g, model, data, pairs, others,
                   close=True)


def measure_settle_xml(harness, xml, g, condim=3):
    """Compile a given scene and read hull-other (floor) contacts after SETTLE."""
    model, data = _drive(harness, xml, g, close=False)
    pairs, others = _contact_record(model, data)
    return _record("", condim, xml, g, model, data, pairs, others,
                   close=False)


def measure_settle(harness, box, variant, condim=3):
    xml, g = _scene(box, variant, condim)
    model, data = _drive(harness, xml, g, close=False)
    pairs, others = _contact_record(model, data)
    return _record(variant, condim, xml, g, model, data, pairs, others,
                   close=False)


@requires_313
def test_positive_scene_solves_at_the_declared_finger_friction(box):
    """The positive's own value: object 1.2, finger 1.5, mixed -> 1.5.

    Seeing 1.5 is also proof that a finger-hull contact exists: a scene with no
    such pair cannot produce a contact friction at all.
    """
    got = measure_close(H, box, "coacd")
    assert got["verdict"] == MEASURED, got["reason"]
    assert got["contact_count"] >= 2, got["contacts"]
    assert got["fingers_in_contact"] == ["finger_l", "finger_r"]
    assert got["friction_slide"] == [FINGER_FRICTION]
    assert {c["dim"] for c in got["contacts"]} == {3}
    assert got["geom_priority"] == {"finger_l": 0, "finger_r": 0, "hulls": [0]}
    assert got["geom_condim"]["hulls"] == [3]


@requires_313
def test_frictionless_negative_solves_at_its_own_low_friction(box):
    """The fix: the 0.0001 hull friction now wins the pair.

    This is the assertion that is RED on the unpatched file (it solved at 1.5).
    """
    got = measure_close(H, box, "frictionless")
    assert got["verdict"] == MEASURED, got["reason"]
    assert got["contact_count"] >= 2, got["contacts"]
    assert got["fingers_in_contact"] == ["finger_l", "finger_r"]
    assert got["geom_priority"]["hulls"] == [1]
    assert got["geom_condim"]["hulls"] == [3]
    assert {c["dim"] for c in got["contacts"]} == {3}
    slide = got["friction_slide"]
    assert len(slide) == 1, slide
    assert slide[0] == pytest.approx(LOW_FRICTION, rel=1e-9)
    # F2 P0 is a LOW-friction negative: not zero, and not silently zero either
    assert 0.0 < slide[0] < 1e-3
    assert slide[0] != FINGER_FRICTION


@requires_313
def test_removing_the_hull_priority_restores_the_old_contact(box):
    """The RED control: one attribute is the whole mechanism.

    Deleting ``priority="1"`` from the scene reproduces the old behaviour
    (1.5), so the green result above cannot come from anything else.  The test
    passes on both the old and the new file, which is the point: it states the
    mechanism, not the fix.
    """
    xml, g = _scene(box, "frictionless")
    stripped = xml.replace(' priority="1"', "")
    old = measure_close_xml(H, stripped, g)
    assert old["verdict"] == MEASURED, old["reason"]
    assert old["friction_slide"] == [FINGER_FRICTION], old["friction_slide"]
    assert old["contact_count"] >= 2
    if ' priority="1"' in xml:
        kept = measure_close_xml(H, xml, g)
        assert kept["friction_slide"] == pytest.approx([LOW_FRICTION],
                                                       rel=1e-9)
        assert old["xml_sha256"] != kept["xml_sha256"]


@requires_313
def test_a_scene_with_no_contact_is_error_not_pass(box):
    """Anti-vacuity: ``wide_gap`` and ``no_hulls`` must return ERROR.

    If either could return a friction value, every assertion above could pass
    on a scene the fingers never touched.
    """
    for variant in ("wide_gap", "no_hulls"):
        got = measure_close(H, box, variant)
        assert got["verdict"] == ERROR, (variant, got)
        assert got["contact_count"] == 0, (variant, got["contacts"])
        assert "no finger-hull contact" in got["reason"]
        assert "friction_slide" not in got, (
            "an ERROR record must not carry a friction value to quote")


@requires_313
def test_priority_moves_only_the_friction_not_the_normal_solver(box):
    """Effective contact dim/solref/solimp do not depend on who wins the pair.

    Both the finger and the hull use MuJoCo's defaults in this scene, so the
    two candidates for the pair's normal parameters are identical; the compiled
    contact must therefore keep the same ``dim``, ``solref`` and ``solimp``
    whether priority is 0 or 1.  Only ``friction`` is allowed to move.
    """
    xml, g = _scene(box, "frictionless")
    stripped = xml.replace(' priority="1"', "")
    arms = [measure_close(H, box, "coacd"),
            measure_close_xml(H, xml, g),
            measure_close_xml(H, stripped, g)]
    for got in arms:
        assert got["contact_count"] >= 2, got
        for c in got["contacts"]:
            assert c["dim"] == 3
            assert c["solref"] == pytest.approx(DEFAULT_SOLREF)
            assert c["solimp"] == pytest.approx(DEFAULT_SOLIMP)
        solver = got["geom_solver"]
        assert solver["finger_solref"] == pytest.approx(
            DEFAULT_SOLREF), solver
        assert solver["hull_solref"] == pytest.approx(DEFAULT_SOLREF), solver
        assert solver["finger_solimp"] == pytest.approx(
            DEFAULT_SOLIMP), solver
        assert solver["hull_solimp"] == pytest.approx(DEFAULT_SOLIMP), solver
        assert solver["finger_solref"] == pytest.approx(
            solver["hull_solref"]), solver
        assert solver["finger_solimp"] == pytest.approx(
            solver["hull_solimp"]), solver


@requires_313
def test_floor_contact_friction_also_follows_the_hull_priority(box):
    """Disclosed side effect: priority is a pair rule.

    With priority=1 the low-friction object also wins its floor contact: the
    old mix ``max(0.0001, 1.0) = 1.0`` becomes 0.0001.  The positive (1.2
    hull) keeps ``max(1.2, 1.0) = 1.2``.  This changes the frictionless arm's
    settle/close behaviour and must be reported, not discovered later.
    """
    xml, g = _scene(box, "frictionless")
    stripped = xml.replace(' priority="1"', "")
    kept = measure_settle_xml(H, xml, g)
    old = measure_settle_xml(H, stripped, g)
    positive = measure_settle(H, box, "coacd")
    for got in (kept, old, positive):
        assert got["verdict"] == MEASURED, got["reason"]
        assert {c["partner"] for c in got["contacts"]} == {"floor"}
        assert {c["dim"] for c in got["contacts"]} == {3}
        for c in got["contacts"]:
            assert c["solref"] == pytest.approx(DEFAULT_SOLREF)
            assert c["solimp"] == pytest.approx(DEFAULT_SOLIMP)
    assert all(c["friction"][0] == pytest.approx(1e-4)
               for c in kept["contacts"]), kept["contacts"]
    assert all(c["friction"][0] == pytest.approx(1.0)
               for c in old["contacts"]), old["contacts"]
    assert all(c["friction"][0] == pytest.approx(1.2)
               for c in positive["contacts"]), positive["contacts"]


@requires_313
def test_only_the_frictionless_object_hull_gets_priority(box):
    """The other two negatives and the positive compile with no priority.

    ``no_hulls`` and ``wide_gap`` are F2's other controls; moving them would
    move the comparison F2 P2 depends on.
    """
    for variant in ("coacd", "no_hulls", "wide_gap"):
        for azimuth_deg in (0.0, 30.0, 90.0):
            for height_fraction in (0.3, 0.5, 0.7):
                for condim in (3, 4):
                    xml, _ = _scene(box, variant, condim, azimuth_deg,
                                    height_fraction)
                    assert "priority" not in xml, (
                        "patch changed %s at az=%g hf=%g condim=%d"
                        % (variant, azimuth_deg, height_fraction, condim))
    for condim in (3, 4):
        xml, _ = _scene(box, "frictionless", condim)
        assert xml.count(' priority="1"') == 1, (
            "this fixture has one object hull")
        root = ET.fromstring(xml)
        hull = root.find(".//geom[@name='hull0']")
        assert hull.get("priority") == "1"
        assert hull.get("condim") == str(condim)
        assert all(g.get("priority") is None
                   for g in root.iter("geom") if g is not hull), (
            "priority leaked onto another geom")


@requires_313
def test_the_fix_does_not_switch_condim(box):
    """``condim`` is the caller's; the fix does not move it to make 0.1 stick."""
    for condim in (3, 4):
        got = measure_close(H, box, "frictionless", condim=condim)
        assert got["verdict"] == MEASURED, got["reason"]
        assert got["condim"] == condim
        assert {c["dim"] for c in got["contacts"]} == {condim}
        assert got["geom_condim"]["hulls"] == [condim]
        assert got["geom_condim"]["finger_l"] == condim
    default = measure_close(H, box, "frictionless")
    assert default["condim"] == 3
    assert {c["dim"] for c in default["contacts"]} == {3}


@requires_313
def test_mass_inertia_and_control_travel_are_not_touched(box):
    """The patch must not buy the contact by changing mass, inertia or travel."""
    xml, g = _scene(box, "frictionless")
    root = ET.fromstring(xml)
    inertial = root.find("./worldbody/body[@name='object']/inertial")
    assert float(inertial.get("mass")) == pytest.approx(0.15)
    assert [float(v) for v in inertial.get("diaginertia").split()] == \
        pytest.approx([9e-5] * 3)
    travel = g["open_x"] - g["close_x"]
    for joint in ("fl", "fr"):
        node = root.find(".//joint[@name='%s']" % joint)
        assert node is not None, joint
        lo, hi = [float(v) for v in node.get("range").split()]
        assert (lo, hi) == pytest.approx((-travel, travel))
    for actuator in ("fl", "fr"):
        node = root.find(".//position[@joint='%s']" % actuator)
        assert node is not None, actuator
        lo, hi = [float(v) for v in node.get("ctrlrange").split()]
        assert (lo, hi) == pytest.approx((-travel, travel))


@requires_313
def test_production_grasp_counts_the_same_finger_contacts(box):
    """Cross-check with production code counting the same moment.

    ``grasp()`` reports how many fingers touch at CLOSE with its own filter;
    this test's driver is the settle+close prefix of that rollout, so the
    counts must agree.
    """
    mesh, path = box
    out = H.grasp(path, [path], mesh, INERTIAL, 0.0, 0.5, "coacd", 3)
    assert out.get("contacts_at_close") == 2, out
    got = measure_close(H, box, "coacd")
    assert len(got["fingers_in_contact"]) == out["contacts_at_close"]
