#!/usr/bin/env python3
"""Behavior tests for the bounded DuoBench intake audit.

The public seam is ``ingest_duobench``'s records and JSON-ready manifests.
Missing evidence and execution errors are deliberately distinct from a gate
rejection, and none of the three may be counted as PASS.
"""
from __future__ import annotations

import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
import ingest_duobench as ID  # noqa: E402


def _license_files():
    return {
        "LICENSE": b"Apache License\nVersion 2.0, January 2004\n",
        "THIRD_PARTY_LICENSES.md": (
            b"# Third-Party Asset Licenses\n"
            b"assets/robots/fr3\nSource: MuJoCo Menagerie Franka FR3 assets.\n"
            b"assets/grippers/franka_hand\nSource: MuJoCo Menagerie Franka hand assets.\n"
            b"## All other contents\n"
            b"All repository-authored Python code, configuration, and other contents "
            b"not listed above are licensed under Apache-2.0.\n"
        ),
        "assets/robots/fr3/LICENSE": (
            b"third-party Franka FR3 assets derived from MuJoCo Menagerie.\n"
            b"License: Apache-2.0.\n../../../THIRD_PARTY_LICENSES.md\n"
        ),
        "assets/grippers/franka_hand/LICENSE": (
            b"third-party Franka hand assets derived from MuJoCo Menagerie.\n"
            b"License: Apache-2.0.\n../../../THIRD_PARTY_LICENSES.md\n"
        ),
    }


def test_missing_license_evidence_is_incomplete_not_pass():
    files = _license_files()
    del files["THIRD_PARTY_LICENSES.md"]

    records, manifest = ID.audit_license_lineage(files)
    summary = ID.summarize_records(records, required=ID.LICENSE_CHECKS)

    assert summary["status"] == ID.INCOMPLETE, summary
    assert summary["counts"][ID.PASS] == 3, summary
    assert summary["counts"][ID.INCOMPLETE] == 1, summary
    assert manifest["object"] is None


def test_license_read_error_is_error_not_fail_or_pass():
    files = _license_files()
    files["LICENSE"] = RuntimeError("disk read failed")

    records, _ = ID.audit_license_lineage(files)
    summary = ID.summarize_records(records, required=ID.LICENSE_CHECKS)

    assert summary["status"] == ID.ERROR, summary
    assert summary["counts"][ID.ERROR] == 1, summary
    assert summary["counts"][ID.FAIL] == 0, summary


def test_license_manifest_separates_original_object_and_robot_lineage():
    records, manifest = ID.audit_license_lineage(_license_files())
    summary = ID.summarize_records(records, required=ID.LICENSE_CHECKS)

    assert summary["status"] == ID.PASS, summary
    assert manifest["object"] == {
        "path_scope": "assets/objects/bin_sort/**",
        "license": "Apache-2.0",
        "upstream_lineage": ["DuoBench"],
        "redistributable": True,
    }
    assert manifest["robot"]["upstream_lineage"] == ["MuJoCo Menagerie", "DuoBench"]
    assert manifest["gripper"]["upstream_lineage"] == ["MuJoCo Menagerie", "DuoBench"]


def test_exact_hash_hit_is_skipped_without_tolerant_matching(tmp_path):
    candidate = tmp_path / "candidate.obj"
    candidate.write_bytes(b"same exact bytes")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    registry = {
        "owned-key": {
            "name": "already_owned",
            "source": "libero",
            "visual_mesh_sha256": digest,
            "descriptor": [0.0] * 19,
        },
    }

    record = ID.audit_exact_hash(candidate, registry)

    assert record.status == ID.SKIPPED, record
    assert record.evidence["method"] == "sha256-bytes"
    assert record.evidence["matches"] == ["owned-key"]


def test_exact_hash_can_cover_registry_entry_via_mapped_upstream_path(tmp_path):
    candidate = tmp_path / "candidate.obj"
    candidate.write_bytes(b"same mapped bytes")
    mirror = tmp_path / "mirror"
    mirrored_mesh = mirror / "assets" / "thing.obj"
    mirrored_mesh.parent.mkdir(parents=True)
    mirrored_mesh.write_bytes(candidate.read_bytes())
    registry = {
        "mapped-key": {
            "name": "mapped_asset",
            "mesh_path_upstream": "/root/upstream/assets/thing.obj",
        },
    }

    record = ID.audit_exact_hash(
        candidate,
        registry,
        path_maps={"/root/upstream": str(mirror)},
    )

    assert record.status == ID.SKIPPED, record
    assert record.evidence["coverage"] == {"covered": 1, "total": 1}
    assert record.evidence["matches"] == ["mapped-key"]


def test_exact_hash_coverage_gap_is_incomplete_not_new(tmp_path):
    candidate = tmp_path / "candidate.obj"
    candidate.write_bytes(b"candidate")
    registry = {
        "uncovered-key": {
            "name": "has_only_a_tolerant_descriptor",
            "descriptor": [0.0] * 19,
            "mesh_path_upstream": "/missing/mesh.obj",
        },
    }

    record = ID.audit_exact_hash(candidate, registry)

    assert record.status == ID.INCOMPLETE, record
    assert record.evidence["coverage"] == {"covered": 0, "total": 1}
    assert record.evidence["uncovered"] == ["uncovered-key"]
    assert "descriptor" not in record.evidence


def test_exact_hash_full_coverage_and_no_hit_is_exact_new(tmp_path):
    candidate = tmp_path / "candidate.obj"
    candidate.write_bytes(b"new bytes")
    registry = {
        "owned-key": {
            "name": "different_asset",
            "visual_mesh_sha256": hashlib.sha256(b"different").hexdigest(),
        },
    }

    record = ID.audit_exact_hash(candidate, registry)

    assert record.status == ID.PASS, record
    assert record.detail == "EXACT_NEW"
    assert record.evidence["coverage"] == {"covered": 1, "total": 1}
    assert record.evidence["covered_registry_entries"] == [{
        "key": "owned-key",
        "visual_mesh_sha256": hashlib.sha256(b"different").hexdigest(),
    }]
    manifest = record.evidence["covered_registry_manifest_sha256"]
    assert len(manifest) == 64
    assert all(character in "0123456789abcdef" for character in manifest)


def _git_blob_sha1(payload):
    return hashlib.sha1(  # noqa: S324 - Git object identity, not security
        b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload,
    ).hexdigest()


def test_minimal_fetch_is_commit_pinned_whitelisted_and_verified(tmp_path):
    payloads = {
        "LICENSE": b"licence bytes",
        "assets/objects/object.obj": b"mesh bytes",
    }
    blobs = {path: (_git_blob_sha1(data), len(data)) for path, data in payloads.items()}
    fetched_urls = []

    def fetcher(url):
        fetched_urls.append(url)
        path = url.split(f"/{ID.DUOBENCH_COMMIT}/", 1)[1]
        return payloads[path]

    destination = tmp_path / "source"
    records = ID.fetch_minimal_source(destination, fetcher=fetcher, blobs=blobs)
    summary = ID.summarize_records(
        records,
        required=[f"fetch:{path}" for path in blobs],
    )

    assert summary["status"] == ID.PASS, summary
    assert sorted(fetched_urls) == sorted(
        f"https://raw.githubusercontent.com/{ID.DUOBENCH_REPO}/"
        f"{ID.DUOBENCH_COMMIT}/{path}"
        for path in blobs
    )
    assert sorted(
        str(path.relative_to(destination))
        for path in destination.rglob("*")
        if path.is_file()
    ) == sorted(blobs)
    assert (destination / "LICENSE").read_bytes() == payloads["LICENSE"]


def test_minimal_fetch_hash_mismatch_is_error_and_publishes_nothing(tmp_path):
    expected = b"authoritative bytes"
    blobs = {"LICENSE": (_git_blob_sha1(expected), len(expected))}
    destination = tmp_path / "source"

    records = ID.fetch_minimal_source(
        destination,
        fetcher=lambda _url: b"tampered bytes",
        blobs=blobs,
    )
    summary = ID.summarize_records(records, required=["fetch:LICENSE"])

    assert summary["status"] == ID.ERROR, summary
    assert summary["counts"][ID.ERROR] == 1, summary
    assert not destination.exists()


_TRI_PRISM_OBJ = b"""\
# Blender 5.1.1
mtllib tri_cylinder.mtl
o Circle.001
v 0.016000 0.000000 0.000000
v -0.008000 0.013856 0.000000
v -0.008000 -0.013856 0.000000
v 0.016000 0.000000 0.032000
v -0.008000 0.013856 0.032000
v -0.008000 -0.013856 0.032000
vn -0.0000 -0.0000 -1.0000
vn -0.0000 -0.0000 1.0000
vn 0.5000 -0.8660 -0.0000
vn -1.0000 -0.0000 -0.0000
vn 0.5000 0.8660 -0.0000
vt 0.000000 0.000000
s 1
f 2/1/1 1/1/1 3/1/1
f 5/1/2 6/1/2 4/1/2
f 1/1/3 6/1/3 3/1/3
f 3/1/4 5/1/4 2/1/4
f 2/1/5 4/1/5 1/1/5
f 1/1/3 4/1/3 6/1/3
f 3/1/4 6/1/4 5/1/4
f 2/1/5 5/1/5 4/1/5
"""

_TRI_PRISM_XML = b"""\
<mujoco model="black_tri_cylinder">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <default>
    <default class="black_tri_cylinder">
      <default class="visual">
        <geom group="2" contype="0" conaffinity="0"/>
      </default>
      <default class="collision">
        <geom group="3" condim="4" margin="0.001"/>
      </default>
    </default>
  </default>
  <asset><mesh name="black_tri_cylinder" file="tri_cylinder.obj"/></asset>
  <worldbody>
    <body name="black_tri_cylinder_body" childclass="black_tri_cylinder">
      <geom type="mesh" class="visual" name="black_tri_cylinder_visual_geom"
            mesh="black_tri_cylinder" rgba="0 0 0 1"/>
      <geom type="mesh" class="collision" name="black_tri_cylinder_collision_geom"
            mesh="black_tri_cylinder" friction="1.2 1.5 0.8" density="20"/>
      <joint type="free" name="black_tri_cylinder_joint"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write_duobench_object_fixture(root):
    xml = root / ID.OBJECT_XML_REL
    mesh = root / ID.OBJECT_MESH_REL
    xml.parent.mkdir(parents=True)
    mesh.parent.mkdir(parents=True)
    xml.write_bytes(_TRI_PRISM_XML)
    mesh.write_bytes(_TRI_PRISM_OBJ)


def test_original_object_runs_only_applicable_cpu_gates_and_refuses_honestly(tmp_path):
    _write_duobench_object_fixture(tmp_path)

    audit = ID.audit_duobench_object(tmp_path)
    records = {record["check"]: record for record in audit["records"]}

    assert records["object:compile"]["status"] == ID.PASS
    assert records["gate:watertight"]["status"] == ID.PASS
    assert records["gate:scale"]["status"] == ID.PASS
    assert records["gate:frame"]["status"] == ID.PASS
    assert records["gate:coacd"]["status"] == ID.INCOMPLETE
    assert records["gate:collision"]["status"] == ID.FAIL
    assert records["gate:collision_dynamic"]["status"] == ID.INCOMPLETE
    assert records["gate:mass"]["status"] == ID.PASS
    assert records["gate:friction"]["status"] == ID.FAIL
    assert records["gate:friction_dynamic"]["status"] == ID.INCOMPLETE
    assert records["gate:render"]["status"] == ID.INCOMPLETE
    assert records["contract:libero_interface"]["status"] == ID.FAIL
    assert records["contract:assert_ingested"]["status"] == ID.INCOMPLETE
    assert audit["measurements"]["extents_m"][2] == 0.032
    assert audit["measurements"]["collision_method"] == "mujoco_convex_hull_of_visual"
    assert audit["measurements"]["source_mesh_watertight"] is False
    assert audit["measurements"]["collision_representation"] == (
        "cpu_reconstruction_of_mujoco_implicit_convex_hull"
    )


def test_missing_object_input_is_incomplete_not_pass(tmp_path):
    audit = ID.audit_duobench_object(tmp_path)
    records = {record["check"]: record for record in audit["records"]}

    assert records["input:object_xml"]["status"] == ID.INCOMPLETE
    assert records["input:object_mesh"]["status"] == ID.INCOMPLETE
    assert records["object:compile"]["status"] == ID.INCOMPLETE
    assert records["gate:watertight"]["status"] == ID.INCOMPLETE
    assert audit["summary"]["status"] == ID.INCOMPLETE


def _write_dual_arm_fixture(root):
    files = {
        "assets/robots/fr3/fr3_complete.xml": b"""\
<mujoco model="fr3_complete">
  <include file="fr3_common.xml"/>
  <include file="fr3.xml"/>
</mujoco>
""",
        "assets/robots/fr3/fr3_common.xml": b"""\
<mujoco model="fr3_common"><asset>
  <material name="robot_material" rgba="1 1 1 1"/>
</asset></mujoco>
""",
        "assets/robots/fr3/fr3.xml": b"""\
<mujoco model="fr3">
  <worldbody><body name="base"><body name="link1">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint1" type="hinge"/><body name="link2">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint2" type="hinge"/><body name="link3">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint3" type="hinge"/><body name="link4">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint4" type="hinge"/><body name="link5">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint5" type="hinge"/><body name="link6">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint6" type="hinge"/><body name="link7">
    <inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/>
    <joint name="joint7" type="hinge"/>
    <site name="attachment_site"/>
    </body></body></body></body></body></body></body></body></worldbody>
  <actuator>
    <position name="act1" joint="joint1" kp="1"/>
    <position name="act2" joint="joint2" kp="1"/>
    <position name="act3" joint="joint3" kp="1"/>
    <position name="act4" joint="joint4" kp="1"/>
    <position name="act5" joint="joint5" kp="1"/>
    <position name="act6" joint="joint6" kp="1"/>
    <position name="act7" joint="joint7" kp="1"/>
  </actuator>
</mujoco>
""",
        "assets/grippers/franka_hand/franka_hand.xml": b"""\
<mujoco model="franka_hand">
  <worldbody><body name="hand">
    <body name="left_finger"><inertial mass=".1" pos="0 0 0" diaginertia=".01 .01 .01"/>
      <joint name="finger_joint1" type="slide"/></body>
    <body name="right_finger"><inertial mass=".1" pos="0 0 0" diaginertia=".01 .01 .01"/>
      <joint name="finger_joint2" type="slide"/></body>
  </body></worldbody>
  <tendon><fixed name="split"><joint joint="finger_joint1" coef="0.5"/>
    <joint joint="finger_joint2" coef="0.5"/></fixed></tendon>
  <actuator><general name="hand_actuator" tendon="split"/></actuator>
</mujoco>
""",
        "assets/scenes/vention_table/vention_world.xml": b"""\
<mujoco model="vention_world"><include file="vention_table.xml"/>
  <worldbody><geom name="floor" type="plane" size="0 0 0.1"/></worldbody>
</mujoco>
""",
        "assets/scenes/vention_table/vention_table.xml": b"""\
<mujoco model="vention_table"><worldbody><body name="vention_table">
  <geom type="box" size="0.5 0.5 0.05"/>
</body></worldbody></mujoco>
""",
        "assets/objects/carry_pot/pot.xml": b"""\
<mujoco model="pot"><worldbody><body name="pot_body">
  <joint name="pot_joint" type="free"/><geom type="box" size="0.05 0.05 0.03"/>
</body></worldbody></mujoco>
""",
        "assets/objects/carry_pot/stove.xml": b"""\
<mujoco model="stove"><worldbody><body name="stove_body">
  <site name="stove_site"/><geom type="box" size="0.2 0.2 0.02"/>
</body></worldbody></mujoco>
""",
        "src/duobench/tasks/carry_pot.py": b"""\
from duobench.utils.vention_config import VentionSceneFR3Duo
INSTRUCTION = "use two arms to carry the pot at the handle on the stove"
TASK_ID = "carry_pot"
def add_task_mujoco(composer):
    composer.add_object_world_frame("pot.xml")
""",
        "src/duobench/utils/vention_config.py": b"""\
from rcs.envs.configs import EmptyWorldFR3Duo
class VentionSceneFR3Duo(EmptyWorldFR3Duo):
    pass
""",
    }
    for rel, payload in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def test_dual_arm_task_compiles_structurally_without_object_gating_robots(tmp_path):
    _write_dual_arm_fixture(tmp_path)

    audit = ID.audit_dual_arm_structure(tmp_path)
    records = {record["check"]: record for record in audit["records"]}

    assert records["task:compile"]["status"] == ID.PASS, audit
    assert records["task:dual_arm_structure"]["status"] == ID.PASS, audit
    assert records["task:canonical_xml"]["status"] == ID.INCOMPLETE, audit
    assert records["task:geometry_payload"]["status"] == ID.INCOMPLETE, audit
    assert records["task:robot_ingest_contract"]["status"] == ID.INCOMPLETE, audit
    assert records["task:object_gate_scope"]["status"] == ID.PASS, audit
    assert audit["measurements"]["left_arm_joint_count"] == 7
    assert audit["measurements"]["right_arm_joint_count"] == 7
    assert audit["measurements"]["left_gripper_joint_count"] == 2
    assert audit["measurements"]["right_gripper_joint_count"] == 2
    assert audit["measurements"]["nu"] == 16
    assert audit["summary"]["status"] == ID.INCOMPLETE


def test_missing_dual_arm_source_is_incomplete_and_never_compiles(tmp_path):
    _write_dual_arm_fixture(tmp_path)
    (tmp_path / "assets/robots/fr3/fr3.xml").unlink()

    audit = ID.audit_dual_arm_structure(tmp_path)
    records = {record["check"]: record for record in audit["records"]}

    assert records["input:assets/robots/fr3/fr3.xml"]["status"] == ID.INCOMPLETE
    assert records["task:compile"]["status"] == ID.INCOMPLETE
    assert audit["summary"]["counts"][ID.ERROR] == 0


def test_dual_arm_compile_crash_is_error_not_zero_success(tmp_path):
    _write_dual_arm_fixture(tmp_path)
    (tmp_path / "assets/objects/carry_pot/pot.xml").write_text("<mujoco><broken>")

    audit = ID.audit_dual_arm_structure(tmp_path)
    records = {record["check"]: record for record in audit["records"]}

    assert records["task:compile"]["status"] == ID.ERROR
    assert audit["summary"]["counts"][ID.ERROR] == 1


def test_run_intake_keeps_phase_statuses_and_counts_separate(tmp_path):
    for rel, payload in _license_files().items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    _write_duobench_object_fixture(tmp_path)
    _write_dual_arm_fixture(tmp_path)
    registry = {
        "owned-key": {
            "name": "different_asset",
            "visual_mesh_sha256": hashlib.sha256(b"different").hexdigest(),
        },
    }

    result = ID.run_intake(tmp_path, registry)

    assert result["phases"]["license_lineage"]["status"] == ID.PASS
    assert result["phases"]["exact_hash"]["status"] == ID.PASS
    assert result["phases"]["object"]["status"] == ID.INCOMPLETE
    assert result["phases"]["task_structure"]["status"] == ID.INCOMPLETE
    assert result["totals"][ID.FAIL] >= 3
    assert result["totals"][ID.INCOMPLETE] >= 1
    assert result["totals"][ID.ERROR] == 0
    assert result["admission"] == "NOT_ADMITTED"


def test_cli_exit_code_refuses_not_admitted_payload():
    assert ID.admission_exit_code({"admission": "ADMITTED"}) == 0
    assert ID.admission_exit_code({"admission": "NOT_ADMITTED"}) != 0
