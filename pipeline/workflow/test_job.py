"""Batch boundary tests using actual engine artifacts and a native MuJoCo consumer."""
import json
from pathlib import Path

import pytest

from workflow.engine import Artifact, NodeType, WorkflowError, read_json, write_json
from workflow.job import job_document, run_job
from workflow.test_engine import scene  # Reuse the existing native MuJoCo source fixture.


def job(source):
    return {'schema': 'gen2sim_job_v1', 'workflow': {
        'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic', 'nodes': [
            {'id': 'source', 'op': 'import_scene', 'inputs': {}, 'parameters': {'source': {'$input': 'scene'}}},
            {'id': 'scene', 'op': 'package_scene', 'inputs': {'source': 'source'}, 'parameters': {}},
            {'id': 'physics', 'op': 'check_mujoco', 'inputs': {'bundle': 'scene'},
             'parameters': {'physics_substeps': {'$resource': 'steps'}}}]},
        'resources': {'steps': 2}, 'outputs': {'scene': 'scene', 'physics': 'physics'},
        'items': [{'id': 'first', 'inputs': {'scene': {'kind': 'manifest', 'path': str(source / 'source.json')}}}]}


def invoke(tmp_path, doc):
    path = tmp_path / 'job.json'
    write_json(path, doc)
    return run_job(path, tmp_path / 'work')


def result(tmp_path, summary, index=0):
    return read_json(tmp_path / 'work' / summary['items'][index]['result'])


def test_batch_failure_preserves_denominator_and_continues(scene, tmp_path):
    doc = job(scene)
    doc['items'] += [{'id': 'missing', 'inputs': {'scene': {'kind': 'manifest', 'path': 'absent.json'}}},
                     {**doc['items'][0], 'id': 'last'}]
    first = invoke(tmp_path, doc)
    assert (first['status'], first['completed'], first['failed']) == ('PARTIAL', 2, 1)
    assert [r['status'] for r in first['items']] == ['COMPLETED', 'FAILED', 'COMPLETED']
    assert result(tmp_path, first, 1)['workflow_result']['phase'] == 'prepare_inputs'
    assert result(tmp_path, first, 2)['task_success'] is None
    repeated = invoke(tmp_path, doc)
    assert (repeated['items'][0]['cached'], repeated['items'][0]['executed']) == (2, 1)
    assert repeated['run_id'] != first['run_id']


def test_changed_source_and_config_invalidate_without_item_rename(scene, tmp_path):
    doc = job(scene)
    first = invoke(tmp_path, doc)
    old_result = tmp_path / 'work' / first['items'][0]['result']
    original_bytes = old_result.read_bytes()
    source = read_json(scene / 'source.json')
    source['input_variant'] = 'new-source-same-item-id'
    write_json(scene / 'source.json', source)
    changed = invoke(tmp_path, doc)
    assert changed['items'][0]['executed'] == 3
    assert old_result.read_bytes() == original_bytes
    doc['resources']['steps'] = 3
    changed_config = invoke(tmp_path, doc)
    report_root = (tmp_path / 'work' / changed_config['items'][0]['result']).parent
    report = read_json(report_root / 'artifacts/physics/report.json')
    assert report['physics_substeps'] == 3
    assert changed_config['items'][0]['cached'] == 2


def test_exported_scene_imports_at_independent_location(scene, tmp_path):
    from workflow.engine import execute
    from workflow.nodes import registry
    import shutil
    first = invoke(tmp_path, job(scene))
    exported = (tmp_path / 'work' / first['items'][0]['result']).parent / 'artifacts/scene'
    shutil.copytree(exported, tmp_path / 'moved')
    graph = {'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic', 'nodes': [
        {'id': 'scene', 'op': 'import_bundle', 'inputs': {}, 'parameters': {'source': '../moved/bundle.json'}},
        {'id': 'physics', 'op': 'check_mujoco', 'inputs': {'bundle': 'scene'}, 'parameters': {'physics_substeps': 2}}]}
    folder = tmp_path / 'independent'
    folder.mkdir()
    write_json(folder / 'workflow.json', graph)
    shutil.rmtree(tmp_path / 'work')
    assert execute(folder / 'workflow.json', folder / 'run', registry())['status'] == 'PASS'


def test_task_failure_is_a_completed_report_not_an_asset_retry(scene, tmp_path, monkeypatch):
    import workflow.job as module
    from workflow.nodes import registry
    def evaluator(parameters, inputs, context):
        write_json(context.output / 'report.json', {'success': False, 'consumer': 'contract-test-evaluator'})
        return Artifact('TaskReport', context.output, inputs['source'].allowed_uses)
    ops = {**registry(), 'fixture_evaluate': NodeType({'source': 'SceneSource'}, 'TaskReport', evaluator, lambda p: None)}
    monkeypatch.setattr(module, 'operations', lambda: ops)
    doc = job(scene)
    doc['workflow']['nodes'] = [doc['workflow']['nodes'][0],
        {'id': 'evaluation', 'op': 'fixture_evaluate', 'inputs': {'source': 'source'}, 'parameters': {}}]
    doc['outputs'] = {'evaluation': 'evaluation'}
    doc['evaluation'] = {'output': 'evaluation', 'file': 'report.json', 'success_key': 'success'}
    summary = invoke(tmp_path, doc)
    assert summary['completed'] == 1 and summary['failed'] == 0
    assert result(tmp_path, summary)['task_success'] is False
    assert summary['items'][0]['executed'] == 2


def test_job_lock_and_duplicate_identifiers(scene, tmp_path):
    doc = job(scene)
    write_json(tmp_path / 'job.json', doc)
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'job.lock').write_text('active')
    with pytest.raises(WorkflowError, match='active or interrupted'):
        run_job(tmp_path / 'job.json', work)
    doc['items'] *= 2
    write_json(tmp_path / 'job.json', doc)
    with pytest.raises(WorkflowError, match='distinct'):
        job_document(tmp_path / 'job.json')


def test_new_textured_glb_keeps_raw_texture_and_reacts_to_changed_bytes(tmp_path):
    import numpy as np
    from PIL import Image
    import trimesh
    mesh = trimesh.creation.box(extents=[0.03, 0.05, 0.07])
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    pixels[:, :, :] = [20, 80, 180, 255]
    pixels[:8, :, :3] = [230, 100, 40]
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(mesh.vertices[:, :2]) / [0.03, 0.05] + 0.5, image=Image.fromarray(pixels))
    raw = tmp_path / 'user.glb'
    raw.write_bytes(trimesh.Scene(mesh).export(file_type='glb'))
    rotation = [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    descriptor = {'kind': 'textured_glb', 'path': 'user.glb', 'units': 'm',
                  'allowed_uses': ['physics_diagnostic'], 'scale_provenance': 'Declared metre CAD dimensions',
                  'functional_axis': {'up': [0, 1, 0], 'frame': 'baked source scene',
                                      'status': 'declared_prior', 'evidence': 'Declared CAD frame'}}
    doc = {'schema': 'gen2sim_job_v1', 'items': [{'id': 'new_item', 'inputs': {'mesh': descriptor}}],
           'outputs': {'mesh': 'mesh'}, 'workflow': {'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic',
           'nodes': [{'id': 'mesh', 'op': 'import_textured_mesh', 'inputs': {},
                      'parameters': {'source': {'$input': 'mesh'}, 'scale': 1, 'T_asset_source': rotation}}]}}
    first = invoke(tmp_path, doc)
    out = (tmp_path / 'work' / first['items'][0]['result']).parent / 'artifacts/mesh'
    assert (out / 'raw/asset.glb').read_bytes() == raw.read_bytes()
    actual = np.asarray(Image.open(out / 'source-visual/base-color.png'))
    # Opaque RGBA sources use the existing RGB atlas adapter; compare retained colour channels.
    np.testing.assert_array_equal(actual, pixels[:, :, :3])
    assert invoke(tmp_path, doc)['items'][0]['cached'] == 1
    assert read_json(out/'source-visual/visual.json')['png_compression_level']==6
    doc['workflow']['nodes'][0]['parameters']['png_compression_level']=1
    fast=invoke(tmp_path,doc)
    fastout=(tmp_path/'work'/fast['items'][0]['result']).parent/'artifacts/mesh'
    assert fast['items'][0]['executed']==1
    np.testing.assert_array_equal(np.asarray(Image.open(fastout/'source-visual/base-color.png')),actual)
    assert (fastout/'visual.msh').read_bytes()==(out/'visual.msh').read_bytes()
    assert read_json(fastout/'source-visual/visual.json')['png_compression_level']==1
    assert invoke(tmp_path,doc)['items'][0]['cached']==1
    mesh.apply_scale(1.1)
    raw.write_bytes(trimesh.Scene(mesh).export(file_type='glb'))
    assert invoke(tmp_path, doc)['items'][0]['executed'] == 1


def test_incomplete_policy_is_unknown_not_a_task_failure(scene, tmp_path, monkeypatch):
    import workflow.job as module
    from workflow.nodes import registry
    def evaluator(parameters, inputs, context):
        write_json(context.output/'evaluation.json',{'schema':'gen2sim_policy_evaluation_v1','status':'PARTIAL',
            'task_success':None,'attempted_cases':2,'completed_cases':1,'successful_cases':1,'failed_task_cases':0})
        return Artifact('PolicyEvaluation',context.output,inputs['source'].allowed_uses)
    monkeypatch.setattr(module,'operations',lambda:{**registry(),'fixture_evaluate':NodeType(
        {'source':'SceneSource'},'PolicyEvaluation',evaluator,lambda p:None)})
    doc=job(scene)
    doc['workflow']['nodes']=[doc['workflow']['nodes'][0],
        {'id':'evaluation','op':'fixture_evaluate','inputs':{'source':'source'},'parameters':{}}]
    doc['outputs']={'evaluation':'evaluation'}
    doc['evaluation']={'output':'evaluation','file':'evaluation.json','success_key':'task_success'}
    summary=invoke(tmp_path,doc);row=result(tmp_path,summary)
    assert row['task_success'] is None and row['evaluation_status']=='PARTIAL'
    assert row['evaluation_counts']=={'attempted_cases':2,'completed_cases':1,'successful_cases':1,'failed_task_cases':0}
