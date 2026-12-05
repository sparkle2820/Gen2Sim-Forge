"""The preparation boundary preserves selection blindness and full candidate counts."""
import copy
import json
from pathlib import Path
import pytest
from workflow.selection_dispatch import prepare, materialize_job
from workflow.engine import WorkflowError

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "selection_dispatch"


def inputs():
    read = lambda name: json.loads((FIXTURES / name).read_text())
    return read("catalog.json"), read("plan.json"), read("bindings.json")


def _stage_runtime(tmp_path, obj):
    """Point runtime.openvla_root and scene bundle manifests inside tmp_path for portable contract tests."""
    ov = tmp_path / "openvla-oft" / "experiments" / "robot" / "libero"
    ov.mkdir(parents=True, exist_ok=True)
    (ov / "run_libero_eval.py").write_text(
        "TASK_MAX_STEPS = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}\n"
    )
    bundle_payload = json.dumps({
        "task": {"suite": "libero_object", "index": 7, "policy_horizon_controls": 280},
        "allowed_uses": ["physics_diagnostic"],
    })
    for sub in ("bound", "base"):
        bdir = tmp_path / "scenes" / sub
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "bundle.json").write_text(bundle_payload)
    raw = (
        json.dumps(obj)
        .replace("/opt/gen2sim-forge/linux-production-20261027/upstream/openvla-oft", str(tmp_path / "openvla-oft"))
        .replace("/opt/gen2sim-forge/collision-route-20261112/run/items/p0_blender_box_new_candidate/job/items/p0_blender_box_new_candidate/graph/nodes/bound/aeb77375eb274bcd87496cc7b2131abe", str(tmp_path / "scenes" / "bound"))
        .replace("/opt/gen2sim-forge/collision-route-20261112/run/items/p0_blender_box_new_candidate/job/items/p0_blender_box_new_candidate/graph/nodes/base/aeb77375eb274bcd87496cc7b2131abe", str(tmp_path / "scenes" / "base"))
    )
    return json.loads(raw)


def test_unique_request_missing_and_outcome_attachment():
    catalog, plan, binding = inputs()
    result = prepare([("new", catalog)], plan, binding)
    assert len(result["selections"]) == 4 and len(result["consumer_requests"]) == 1
    assert len(result["consumer_requests"][0]["logical_slots"]) == 4
    changed = prepare([("new", catalog)], plan, binding, [{"id": "p0_blender_box_new", "task_group": "milk", "success": True}])
    assert changed["selections"] == result["selections"]
    assert changed["consumer_requests"] == result["consumer_requests"]
    missing = prepare([("new", catalog)], plan)
    assert len(missing["candidates"]) == 1 and missing["candidates"][0]["scheduling_status"] == "missing_binding"
    assert missing["consumer_requests"] == []
    catalog["candidates"][0]["success"] = True
    with pytest.raises((ValueError, WorkflowError)):
        prepare([("new", catalog)], plan, binding)


def test_native_job_template_and_reference_are_separate(tmp_path):
    catalog, plan, binding = inputs()
    catalog = _stage_runtime(tmp_path, catalog)
    binding = _stage_runtime(tmp_path, binding)
    result = prepare([("new", catalog)], plan, binding)
    reference = _stage_runtime(tmp_path, json.loads((FIXTURES / "reference.json").read_text()))
    path = materialize_job(result, tmp_path, reference)
    job = json.loads(path.read_text())
    assert len(job["items"]) == 2
    assert job["execution"]["policy_worker_lifetime"] == "job"
    assert [n["op"] for n in job["workflow"]["nodes"]] == ["import_bundle", "evaluate_scene_policy"]
    assert len(materialize_job(result, tmp_path, [result["consumer_requests"][0]]).read_text()) > 0
    assert len(json.loads(path.read_text())["items"]) == 1
    bad = copy.deepcopy(result)
    bad["consumer_requests"][0]["identity"]["horizon"] = 281
    with pytest.raises(ValueError, match="horizon"):
        materialize_job(bad, tmp_path)


def test_unselected_and_missing_denominator():
    catalog, plan, binding = inputs()
    extra = copy.deepcopy(catalog["candidates"][0])
    extra["id"] = "missing"
    extra["consumer_binding"] = {"runtime": None}
    catalog["candidates"].append(extra)
    result = prepare([("new", catalog)], dict(plan, count=1), binding)
    assert len(result["candidates"]) == 2
    assert any(r["scheduling_status"] == "missing_binding" for r in result["candidates"])
    assert all(r["observed_status"] == "unobserved" for r in result["candidates"])
