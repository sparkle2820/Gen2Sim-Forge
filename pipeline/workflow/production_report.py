"""Outcome-preserving stage yield from one immutable Job batch, without rerunning it."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

from .engine import WorkflowError, member, read_json, sha256


STAGES = {
    'import_job_observations': 'observation_handoff', 'import_job_scene': 'scene_handoff',
    'import_job_gaussian': 'gaussian_handoff',
    'import_mesh': 'asset_import', 'import_textured_mesh': 'asset_import',
    'render_mesh_observations': 'camera_observations',
    'render_textured_observations': 'camera_observations',
    'import_video': 'camera_observations',
    'import_generated_observations': 'generated_observations',
    'materialize_controlled_video': 'controlled_video',
    'simplify_textured_collision': 'collision_simplification',
    'decompose_mesh': 'collision_decomposition',
    'decompose_textured_mesh': 'collision_decomposition',
    'import_scene': 'scene_import', 'import_bundle': 'scene_import',
    'package_scene': 'scene_packaging',
    'bind_mesh': 'asset_scene_binding', 'bind_textured_mesh': 'asset_scene_binding',
    'fit_gaussian': 'gaussian_fit', 'fit_generated_gaussian': 'gaussian_fit',
    'attach_gaussian': 'gaussian_attachment',
    'configure_scene_physics': 'instance_physics',
    'check_mujoco': 'physics_consumer', 'check_libero': 'transition_consumer',
    'check_gaussian_scene': 'appearance_consumer',
    'capture_scene_annotations': 'perception_labels',
    'export_policy_supervision': 'action_data',
    'evaluate_scene_policy': 'policy_evaluation',
    'evaluate_trained_scene_policy': 'policy_evaluation',
    'evaluate_oft_output': 'policy_evaluation',
    'import_policy_evaluation': 'evaluation_import',
}
ITEM_STATUSES = {'COMPLETED', 'PARTIAL', 'FAILED', 'PENDING', 'BLOCKED'}


def _times(value: dict | None) -> dict:
    """Retain measured components; never impute unknown times or subtract latency."""
    result = {}
    for key, number in (value or {}).items():
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise WorkflowError('Production timings must be finite nonnegative numbers')
        result[key] = number
    return result


def _producers(item: dict) -> list[dict]:
    rows = []
    for name, source in item['inputs'].items():
        row = {'input': name, 'kind': source['kind']}
        if source['kind'] == 'ark3d':
            model = source['request']['model']
            row.update(channel='Volcengine Ark', channel_model_id=model,
                       model_family='Rodin/Hyper3D' if model.startswith('hyper3d') else
                       ('Seed3D' if model.startswith('seed3d') else 'unclassified'),
                       action=source['action'], seed=source['request'].get('seed'))
        elif source['kind'] == 'vlm_blender':
            row['model_family'] = 'VLM/declared plan + Blender'
        elif source['kind'] == 'queue_artifact':
            row.update(model_family='upstream export; see bound source provenance', binding=source['binding'])
        else:
            metadata = source.get('generator', {})
            row['model_family'] = metadata.get('model_family', 'undeclared') if isinstance(metadata, dict) else 'undeclared'
        rows.append(row)
    return rows


def summarize(document: dict, batch: dict, results: list[dict]) -> dict:
    """Summarize the observed prefix of one batch; item counts are not object/episode counts."""
    if document.get('schema') != 'gen2sim_job_v1' or batch.get('schema') != 'gen2sim_job_result_v1':
        raise WorkflowError('Production summary requires a Job and its batch result')
    planned = {row['id']: row for row in document['items']}
    recorded = {row['item_id']: row for row in results}
    ids = [row['id'] for row in batch['items']]
    if (len(planned) != len(document['items']) or len(recorded) != len(results)
            or len(ids) != len(set(ids)) or set(ids) != set(recorded) or not set(ids) <= set(planned)):
        raise WorkflowError('Batch/item identities differ or contain duplicates')
    from .job import _resolve
    graphs, stages = {}, {}
    for name, item in planned.items():
        # Use the existing template binder; this performs no producer/file I/O.
        graph = _resolve(document['workflow'], {key: 'bound:' + key for key in item['inputs']},
                         document.get('resources', {}),
                         {**document.get('parameters', {}), **item.get('parameters', {})})
        nodes = graph['nodes']
        if len({row['id'] for row in nodes}) != len(nodes):
            raise WorkflowError('Workflow node identities must be distinct')
        graphs[name] = nodes
        for stage in {STAGES.get(row['op'], 'operation:' + row['op']) for row in nodes}:
            aggregate = stages.setdefault(stage, {'requested_items': 0, 'unobserved_items': 0,
                'completed_items': 0, 'failed_items': 0, 'partial_items': 0,
                'blocked_items': 0, 'not_run_items': 0, 'executed_nodes': 0, 'cached_nodes': 0})
            aggregate['requested_items'] += 1
            aggregate['unobserved_items'] += 1
    output_rows, exports = [], Counter()
    for receipt in batch['items']:
        item = recorded[receipt['id']]
        if item['status'] not in ITEM_STATUSES or receipt['status'] != item['status']:
            raise WorkflowError('Batch and item execution statuses differ')
        if item['input_configuration'] != planned[item['item_id']]:
            raise WorkflowError('Item configuration differs from the frozen batch Job')
        nodes = graphs[item['item_id']]
        node_ids = {row['id'] for row in nodes}
        graph = item['workflow_result']
        events = graph.get('nodes', graph.get('completed_nodes', []))
        observed = {row['id']: row for row in events}
        if len(observed) != len(events) or not set(observed) <= node_ids:
            raise WorkflowError('Observed node identities differ from the batch workflow')
        failed = graph.get('node') if graph.get('status') == 'FAILED' else None
        if failed is not None and (failed not in node_ids or failed in observed):
            raise WorkflowError('Failed node identity conflicts with the workflow events')
        per_stage = {}
        for node in nodes:
            stage = STAGES.get(node['op'], 'operation:' + node['op'])
            event = observed.get(node['id'])
            if event and (event['op'] != node['op'] or event['status'] not in ('SUCCEEDED', 'CACHED', 'FAILED', 'BLOCKED')):
                raise WorkflowError('Observed operation or node state differs from the workflow')
            status = event['status'] if event else ('FAILED' if node['id'] == failed else 'NOT_RUN')
            timing = _times(event.get('timing')) if event else {}
            per_stage.setdefault(stage, []).append({'id': node['id'], 'op': node['op'],
                'status': status, 'operational_timing_s': timing,
                **{k: event[k] for k in ('error_type', 'error', 'blocked_by') if event and k in event}})
        item_stages = {}
        for stage, rows in per_stage.items():
            counts = Counter(row['status'] for row in rows)
            done = counts['SUCCEEDED'] + counts['CACHED']
            status = ('FAILED' if counts['FAILED'] else 'COMPLETED' if done == len(rows)
                      else 'PARTIAL' if done else 'BLOCKED' if counts['BLOCKED'] else 'NOT_RUN')
            item_stages[stage] = {'status': status, 'nodes': rows}
            aggregate = stages[stage]
            aggregate['unobserved_items'] -= 1
            aggregate[{'COMPLETED': 'completed_items', 'FAILED': 'failed_items',
                       'PARTIAL': 'partial_items', 'BLOCKED': 'blocked_items', 'NOT_RUN': 'not_run_items'}[status]] += 1
            aggregate['executed_nodes'] += counts['SUCCEEDED']
            aggregate['cached_nodes'] += counts['CACHED']
        success = item.get('task_success')
        if success is not None and type(success) is not bool:
            raise WorkflowError('Task success must be boolean or unobserved')
        item_exports = Counter(row['kind'] for row in item['artifacts'].values())
        exports.update(item_exports)
        output_rows.append({'id': item['item_id'], 'execution_status': item['status'],
            'task_success': success, 'producers': _producers(item['input_configuration']),
            'evaluation_counts': item.get('evaluation_counts'),
            'failure': {key: graph[key] for key in ('phase', 'node', 'error_type', 'error') if key in graph},
            'export_failure': {key: item[key] for key in ('phase', 'error_type', 'error') if key in item},
            'stages': item_stages, 'exported_artifacts_by_kind': dict(item_exports),
            'operational_timing_s': _times({'elapsed_s': item['elapsed_s'], **item.get('timing', {})})})
    counts = Counter(row['execution_status'] for row in output_rows)
    return {'schema': 'gen2sim_production_summary_v1', 'batch_run_id': batch['run_id'],
        'batch_status': batch['status'], 'planned_items': len(planned), 'observed_items': len(results),
        'unobserved_items': len(planned) - len(results),
        'execution_counts': {key: counts[key] for key in sorted(ITEM_STATUSES)},
        'task_result_counts': {'true': sum(r['task_success'] is True for r in output_rows),
                               'false': sum(r['task_success'] is False for r in output_rows),
                               'unobserved': sum(r['task_success'] is None for r in output_rows)},
        'stages': stages, 'exported_artifacts_by_kind': dict(exports), 'items': output_rows,
        'producer_budget': document.get('producer_budget', {}),
        'producer_requests': batch.get('producer_requests'),
        'new_api_calls': batch.get('new_api_calls'),
        'performance_eligible': False,
        'timing_scope': 'Operational Job/node records; matched local performance uses a separate experiment receipt',
        'counting_unit': 'Configured Job items; repeated items, independent assets and episodes require separate grouping',
        'scope': 'Execution/stage/export yield; task outcome, label quality, training eligibility and real transfer have separate evidence'}


def summarize_workspace(workspace: str | Path, result: str | Path | None = None) -> dict:
    workspace = Path(workspace).resolve()
    path = member(workspace, str(result or 'latest.json'))
    batch = read_json(path)
    if batch.get('schema') != 'gen2sim_job_result_v1':
        raise WorkflowError('Expected Job batch result, not a queue or workflow result')
    folder = member(workspace, 'batches/' + batch['run_id'])
    document_path = folder / 'job.json'
    results = []
    identities = []
    for row in batch['items']:
        item_path = member(folder, row['id'] + '/result.json')
        if member(workspace, row['result']) != item_path:
            raise WorkflowError('Item result reference escapes its batch identity')
        results.append(read_json(item_path))
        identities.append({'item_id': row['id'], 'result_sha256': sha256(item_path)})
    report = summarize(read_json(document_path), batch, results)
    report['source'] = {'job_sha256': sha256(document_path), 'batch_result_sha256': sha256(path),
                        'item_results': identities}
    return report
