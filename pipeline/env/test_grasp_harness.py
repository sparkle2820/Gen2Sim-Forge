#!/usr/bin/env python3
"""Regression tests for the four defects W4e found in the grasp sweep.

Each of them produced a confident wrong number rather than an error, and three
of the four are invisible in the XML the harness formats -- they only appear
once MuJoCo has compiled it.  So these tests read the compiled model, not the
string.

The last test is the general one: every negative control must compile to a
DIFFERENT scene from the positive.  `wide_gap` failed that invariant from the
beginning, and nothing noticed, because a control that IS the positive reports
a cheerful PASS.
"""
import math
import os
import sys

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

from grasp_harness import (  # noqa: E402
    AZIMUTHS_DEG,
    GRIP_BITE_M,
    NEGATIVES,
    WIDE_GAP_CLEARANCE_M,
    build_scene,
    friction_string,
    inertial_from_mjcf,
    width_along,
)
from physics_acceptance import ERROR  # noqa: E402


@pytest.fixture(scope="module")
def box_obj(tmp_path_factory):
    """A real .obj on disk: MuJoCo will not compile a mesh asset without one."""
    m = _Mesh()
    p = tmp_path_factory.mktemp("mesh") / "box.obj"
    lines = ["v %.6f %.6f %.6f" % tuple(v) for v in m.vertices]
    lines += ["f %d %d %d" % tuple(f + 1) for f in m.faces]
    p.write_text(chr(10).join(lines) + chr(10))
    return str(p)


class _Mesh:
    """A box, as trimesh would present one: vertices, faces and bounds."""

    def __init__(self, ext=(0.08, 0.04, 0.02), origin_at_base=False):
        ex, ey, ez = [e / 2 for e in ext]
        z0, z1 = (0.0, ext[2]) if origin_at_base else (-ez, ez)
        self.vertices = np.array(
            [[sx * ex, sy * ey, z] for z in (z0, z1)
             for sx in (-1, 1) for sy in (-1, 1)], dtype=float)
        self.faces = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                               [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6],
                               [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]])
        self.bounds = np.array([self.vertices.min(axis=0),
                                self.vertices.max(axis=0)])


INERTIAL = {"com": [0.0, 0.0, 0.0], "mass_kg": 0.05,
            "inertia_diag": [1e-5, 1e-5, 1e-5]}


def _compile(obj, **kw):
    mesh = kw.pop("mesh", None) or _Mesh()
    xml, g = build_scene(obj, [obj], mesh, kw.pop("inertial", INERTIAL),
                         kw.pop("azimuth_deg", 0.0), kw.pop("height_fraction", 0.5),
                         kw.pop("variant", "coacd"), kw.pop("condim", 3))
    return mujoco.MjModel.from_xml_string(xml), g, xml


def test_the_hand_rotates_by_the_azimuth_it_was_asked_for(box_obj):
    """The degrees/radians defect: `euler` without `<compiler angle="radian"/>`.

    Six azimuths turned the hand 0.00-2.62 degrees while the gripper opening was
    computed along the full requested azimuth, so five of every six poses were
    opened for a direction the fingers never took.
    """
    for az in AZIMUTHS_DEG:
        model, _, _ = _compile(box_obj, azimuth_deg=az)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        close_dir = np.array(data.xmat[hand]).reshape(3, 3) @ np.array([1.0, 0, 0])
        want = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
        assert close_dir == pytest.approx(want, abs=1e-9), (
            "az=%g compiled to a closing direction of %s" % (az, close_dir))


def test_the_scene_declares_the_angle_unit_it_uses(box_obj):
    _, _, xml = _compile(box_obj)
    assert '<compiler angle="radian"/>' in xml


def test_wide_gap_stops_the_fingers_clear_of_the_object(box_obj):
    """The negative that was a no-op: it fell through to the positive's scene."""
    _, nominal, _ = _compile(box_obj, variant="coacd")
    _, wide, _ = _compile(box_obj, variant="wide_gap")
    assert nominal["width"] == pytest.approx(wide["width"])
    assert nominal["close_x"] == pytest.approx(wide["width"] / 2 - GRIP_BITE_M)
    assert wide["close_x"] == pytest.approx(wide["width"] / 2 + WIDE_GAP_CLEARANCE_M)
    assert wide["close_x"] > nominal["close_x"]
    # and the fingers must still travel, or the control tests nothing either
    assert wide["open_x"] > wide["close_x"]


def test_every_negative_compiles_to_a_different_scene_than_the_positive():
    """The invariant that would have caught `wide_gap` on the day it was written.

    A control identical to the positive cannot discriminate, and it reports
    PASS, which reads as "the harness is sound".
    """
    mesh = _Mesh()
    base = build_scene("v.obj", ["h0.obj"], mesh, INERTIAL, 0.0, 0.5, "coacd")[0]
    for variant in NEGATIVES:
        other = build_scene("v.obj", ["h0.obj"], mesh, INERTIAL, 0.0, 0.5, variant)[0]
        assert other != base, "%s compiles the positive scene" % variant


def test_the_centre_of_mass_goes_where_the_package_says(box_obj):
    """Defect 3: `pos="0 0 0"` put A04's mass 56.3 mm below where it belongs."""
    mesh = _Mesh(origin_at_base=True)
    inertial = {"com": [0.0, 0.0, 0.01], "mass_kg": 0.05,
                "inertia_diag": [1e-5, 1e-5, 1e-5]}
    model, g, _ = _compile(box_obj, mesh=mesh, inertial=inertial)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    assert float(data.xipos[obj][2]) == pytest.approx(
        0.01 + g["lift_to_floor"], abs=1e-9)


def test_friction_declares_only_what_condim_models(box_obj):
    """Defect 4: a torsional coefficient that condim=3 never reads."""
    assert friction_string(1.2, 3) == "1.2"
    assert friction_string(1.2, 4) == "1.2 0.02 0.002"
    model3, _, _ = _compile(box_obj, condim=3)
    model4, _, _ = _compile(box_obj, condim=4)
    fl3 = mujoco.mj_name2id(model3, mujoco.mjtObj.mjOBJ_GEOM, "finger_l")
    fl4 = mujoco.mj_name2id(model4, mujoco.mjtObj.mjOBJ_GEOM, "finger_l")
    assert int(model3.geom_condim[fl3]) == 3
    assert int(model4.geom_condim[fl4]) == 4


def test_width_is_measured_along_the_requested_azimuth():
    mesh = _Mesh(ext=(0.08, 0.04, 0.02))
    w0, _ = width_along(mesh, 0.0, 0.0, 0.0, 0.02)
    w90, _ = width_along(mesh, 90.0, 0.0, 0.0, 0.02)
    assert w0 == pytest.approx(0.08, abs=1e-9)
    assert w90 == pytest.approx(0.04, abs=1e-9)


def test_inertial_from_mjcf_reads_the_package(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text('<mujoco><worldbody><body><inertial pos="0.1 0.2 0.3" '
                 'mass="0.5" diaginertia="1 2 3"/></body></worldbody></mujoco>')
    got = inertial_from_mjcf(p)
    assert got["verdict"] == "PASS"
    assert got["com"] == [0.1, 0.2, 0.3]
    assert got["mass_kg"] == 0.5
    assert got["inertia_diag"] == [1.0, 2.0, 3.0]


def test_inertial_from_mjcf_reports_what_it_cannot_read(tmp_path):
    missing = tmp_path / "nope.xml"
    assert inertial_from_mjcf(missing)["verdict"] == ERROR
    empty = tmp_path / "empty.xml"
    empty.write_text("<mujoco><worldbody><body/></worldbody></mujoco>")
    assert inertial_from_mjcf(empty)["verdict"] == ERROR
    bad = tmp_path / "bad.xml"
    bad.write_text('<mujoco><worldbody><body><inertial pos="0 0" mass="1" '
                   'diaginertia="1 2 3"/></body></worldbody></mujoco>')
    assert inertial_from_mjcf(bad)["verdict"] == ERROR


def test_a_solid_object_is_not_scored_for_a_cavity_it_does_not_have(box_obj):
    """A01 is a box whose deepest dent is 0.5 mm and it scored a cavity FAIL.

    Running the check anyway produces a confident verdict about a feature the
    object does not have -- the answer is NOT_APPLICABLE, which is not the same
    as passing.
    """
    from grasp_harness import cavity_check
    from physics_acceptance import NOT_APPLICABLE

    got = cavity_check([box_obj], _Mesh(), probe_radius_m=0.008)
    assert got["verdict"] == NOT_APPLICABLE
    assert "cannot enter" in got["reason"]


def _bowl_obj(tmp_path, dx: float):
    """An open bowl (rim r=50 mm, floor 8 mm up) with its ORIGIN displaced by dx.

    The cavity axis is at (dx, 0); the mesh origin is not.  Dropping the probe
    at the origin then misses the bowl entirely once dx exceeds the rim radius.
    """
    import numpy as np

    n, r_rim, r_floor, floor_z, rim_z = 32, 0.05, 0.02, 0.008, 0.05
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = lambda rad, z: np.stack(  # noqa: E731
        [rad * np.cos(ang) + dx, rad * np.sin(ang), np.full(n, z)], axis=1)
    verts = np.vstack([ring(r_rim, rim_z), ring(r_floor, floor_z),
                       ring(r_rim, 0.0), [[dx, 0.0, floor_z]], [[dx, 0.0, 0.0]]])
    c_in, c_out = 3 * n, 3 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i],          # inner wall
                  [2 * n + i, 2 * n + j, j], [2 * n + i, j, i],  # outer wall
                  [n + i, n + j, c_in], [2 * n + j, 2 * n + i, c_out]]
    faces = np.asarray(faces)
    p = tmp_path / ("bowl_dx%03d.obj" % int(dx * 1000))
    lines = ["v %.6f %.6f %.6f" % tuple(v) for v in verts]
    lines += ["f %d %d %d" % tuple(f + 1) for f in faces]
    p.write_text(chr(10).join(lines) + chr(10))

    class _M:
        pass
    m = _M()
    m.vertices, m.faces = verts, faces
    m.bounds = np.array([verts.min(axis=0), verts.max(axis=0)])
    return str(p), m


def test_cavity_probe_is_dropped_on_the_cavity_axis_not_the_mesh_origin(tmp_path):
    """The probe used to start at (0, 0) while the floor was measured on the
    rim centroid.  For an asset modelled with its origin off the cavity axis the
    two differ, and a probe that starts outside the bowl reports "never entered"
    about a cavity that is wide open.
    """
    from grasp_harness import cavity_check
    from physics_acceptance import PASS

    # MuJoCo convexifies a mesh geom, so this hull fills its own bowl and the
    # verdict would be FAIL either way.  The defect under test is the LANDING
    # POINT, so that is what the assertions read: on the axis, not at the
    # origin, and therefore not reported as "never entered".
    obj, mesh = _bowl_obj(tmp_path, dx=0.08)      # axis 80 mm from the origin
    got = cavity_check([obj], mesh, probe_radius_m=0.008)
    assert "probe_rest_xy_m" in got, got
    rx, ry = got["probe_rest_xy_m"]
    # a probe dropped at the origin lands ~80 mm from the axis and is reported
    # as "never entered"; dropped on the axis it stays within the rim
    assert abs(rx - 0.08) < 0.05 and abs(ry) < 0.05, got
    assert "never entered" not in got.get("reason", ""), got


def test_inertial_from_mjcf_reads_a_full_inertia_tensor(tmp_path):
    """MJCF allows `fullinertia` and the W6 batch writes it, because a body whose
    principal axes are not the body axes cannot be stated as a diagonal alone.
    The harness used to read only `diaginertia` and returned ERROR for those
    packages -- a fourteen-asset batch that no physics check could load."""
    xml = tmp_path / "pkg.xml"
    xml.write_text("""<mujoco model="p">
      <worldbody><body name="o">
        <inertial pos="0 0 0.01" mass="0.25"
                  fullinertia="2e-4 3e-4 4e-4 0 0 0"/>
        <geom type="box" size="0.01 0.01 0.01"/>
      </body></worldbody>
    </mujoco>
    """, encoding="utf-8")
    out = inertial_from_mjcf(xml)
    assert out["verdict"] == "PASS"
    assert out["mass_kg"] == 0.25
    assert out["com"] == [0.0, 0.0, 0.01]
    assert out["inertia_diag"] == pytest.approx([2e-4, 3e-4, 4e-4])
    assert "fullinertia" in out["inertia_frame"]


def test_inertial_from_mjcf_needs_one_of_the_two_spellings(tmp_path):
    xml = tmp_path / "pkg.xml"
    xml.write_text("""<mujoco model="p">
      <worldbody><body name="o">
        <inertial pos="0 0 0" mass="0.25"/>
        <geom type="box" size="0.01 0.01 0.01"/>
      </body></worldbody>
    </mujoco>
    """, encoding="utf-8")
    out = inertial_from_mjcf(xml)
    assert out["verdict"] != "PASS"
    assert "diaginertia" in out["reason"] and "fullinertia" in out["reason"]
