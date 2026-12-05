"""New-input batch jobs over the existing typed workflow engine (Python >=3.10)."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from uuid import uuid4

from .engine import WorkflowError, execute, member, read_json, sha256, validate, write_json
from .providers import ProducerBlocked, ProducerPending


def operations() -> dict:
    from .nodes import registry
    from .asset_observation_nodes import registry as cameras
    from collision_proxy import registry as proxies
    return {**registry(), **cameras(), **proxies()}


@contextmanager
def job_lock(workspace: Path):
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / 'job.lock'
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise WorkflowError(f'Job workspace is active or interrupted: {path}') from exc
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump({'pid': os.getpid()}, stream)
        yield
    finally:
        path.unlink()


def _identifier(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', value) is not None


def _resolve(value: object, inputs: dict, resources: dict, parameters: dict) -> object:
    if isinstance(value, dict):
        for token, bindings in (('$input', inputs), ('$resource', resources), ('$parameter', parameters)):
            if token in value:
                if set(value) != {token} or not isinstance(value[token], str) or value[token] not in bindings:
                    raise WorkflowError(f'Invalid or missing {token} binding')
                return bindings[value[token]]
        return {key: _resolve(val, inputs, resources, parameters) for key, val in value.items()}
    if isinstance(value, list):
        return [_resolve(val, inputs, resources, parameters) for val in value]
    return value


def job_document(path: Path, *, item_ids: list[str] | None = None) -> dict:
    doc = read_json(path)
    if doc.get('schema') != 'gen2sim_job_v1':
        raise WorkflowError('Expected gen2sim_job_v1')
    if not isinstance(doc.get('workflow'), dict) or not isinstance(doc.get('items'), list) or not doc['items']:
        raise WorkflowError('A job needs one workflow template and nonempty items')
    resources = doc.get('resources', {})
    execution=doc.get('execution',{})
    if (not isinstance(execution,dict) or set(execution)-{'policy_worker_lifetime','gaussian_worker_lifetime'}
            or any(execution.get(key,'request') not in ('request','job')
                   for key in ('policy_worker_lifetime','gaussian_worker_lifetime'))):
        raise WorkflowError('execution worker lifetimes must be request or job')
    if not isinstance(resources, dict):
        raise WorkflowError('resources must be an object')
    if not isinstance(doc.get('parameters', {}), dict):
        raise WorkflowError('parameters must be an object')
    if not isinstance(doc.get('producer_budget', {}), dict):
        raise WorkflowError('producer_budget must be an object')
    outputs = doc.get('outputs')
    if not isinstance(outputs, dict) or not outputs or any(not _identifier(k) or not _identifier(v) for k, v in outputs.items()):
        raise WorkflowError('outputs must map named exports to node IDs')
    evaluation = doc.get('evaluation')
    if evaluation is not None:
        if (not isinstance(evaluation, dict) or set(evaluation) != {'output', 'file', 'success_key'}
                or evaluation['output'] not in outputs or not isinstance(evaluation['success_key'], str)
                or not evaluation['success_key']):
            raise WorkflowError('evaluation needs an exported output, report file and explicit success_key')
        member(path.parent, evaluation['file'])
    if item_ids is not None:
        known = set()
        for item in doc['items']:
            if not isinstance(item, dict) or not _identifier(item.get('id')) or item['id'] in known:
                raise WorkflowError('Item IDs must be distinct lowercase identifiers')
            known.add(item['id'])
        if (not isinstance(item_ids, list) or not item_ids
                or any(not isinstance(value, str) for value in item_ids)
                or len(set(item_ids)) != len(item_ids) or not set(item_ids) <= known):
            raise WorkflowError('item_ids must select distinct existing Job item IDs')
        doc = dict(doc, items=[item for item in doc['items'] if item['id'] in item_ids])
    ids = set()
    for item in doc['items']:
        if not isinstance(item, dict) or not _identifier(item.get('id')) or item['id'] in ids:
            raise WorkflowError('Item IDs must be distinct lowercase identifiers')
        ids.add(item['id'])
        if not isinstance(item.get('inputs'), dict) or not item['inputs']:
            raise WorkflowError('Each item needs named inputs')
        if not isinstance(item.get('parameters', {}), dict):
            raise WorkflowError('Item parameters must be an object')
        for name, source in item['inputs'].items():
            if not _identifier(name) or not isinstance(source, dict):
                raise WorkflowError('Input descriptors need lowercase names and objects')
            if 'asset_metadata'in source:
                from .asset_metadata import validate_overrides
                validate_overrides(source['asset_metadata'])
            if source.get('kind') == 'queue_artifact':
                if set(source) != {'kind', 'binding'} or not _identifier(source.get('binding')):
                    raise WorkflowError('Queue artifact input requires one named binding')
            elif source.get('kind') == 'ark3d':
                from .providers import validate_source
                validate_source(source)
            elif source.get('kind') == 'vlm_blender':
                from .cad_producer import validate_source
                validate_source(source)
            elif source.get('kind') == 'libero_task':
                settings = source.get('settings')
                if (not isinstance(settings, dict) or set(settings) != {'suite', 'index', 'initial_state_index', 'env_seed'}
                        or not isinstance(settings['suite'], str)
                        or any(type(settings[k]) is not int or settings[k] < 0 for k in ('index', 'initial_state_index', 'env_seed'))
                        or not isinstance(source.get('semantic_object'), str) or not source['semantic_object']):
                    raise WorkflowError('LIBERO task needs suite/index/initial_state_index/env_seed and semantic_object')
            elif source.get('kind') not in ('manifest', 'solid_glb', 'textured_glb') or not isinstance(source.get('path'), str):
                raise WorkflowError('Input needs a manifest/GLB path or a LIBERO task descriptor')
        # Validate bindings/graph structure without opening source files. Missing sources are item results.
        graph = _resolve(doc['workflow'], {k: str(path.parent / v.get('path', 'source.json')) for k, v in item['inputs'].items()},
                         resources, {**doc.get('parameters', {}), **item.get('parameters', {})})
        ordered = validate(graph, operations())
        if not set(outputs.values()).issubset({n['id'] for n in ordered}):
            raise WorkflowError('An exported node is absent from the workflow')
    return doc


def _prepare(source: dict, base: Path, destination: Path, use: str, producer_context: dict) -> str:
    if source['kind'] == 'queue_artifact':
        reference = producer_context.get('artifact_bindings', {}).get(source['binding'])
        if reference is None:
            raise ProducerBlocked('Queue artifact binding is unavailable: ' + source['binding'])
        from .artifact_handoff import checked
        checked(reference, reference['kind'], use)
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / 'source.json', reference)
        return str(destination / 'source.json')
    if source['kind'] == 'vlm_blender':
        from .cad_producer import prepare
        built = prepare(source, base, destination / 'producer',
                        **{k: v for k, v in producer_context.items() if k in ('ledger', 'budget', 'execute', 'counters')})
        write_json(destination/'producer-result.json', {k:str(v) if isinstance(v,Path) else v for k,v in built.items()})
        generator = {'planner_provider': 'DeepSeek' if built['provenance'].get('plan_origin')=='completed_api_response' else 'declared_plan',
                     'asset_builder': 'Blender bounded procedural mesh', 'representation': 'mesh, not B-rep CAD',
                     'plan': built['provenance'], 'builder_sha256': built['builder_sha256'],
                     'render_mode': built['render_mode'], 'rendered_frames': built['rendered_frames']}
        descriptor = {'kind':'solid_glb','path':str(built['asset']),'units':'m','rgba':built['rgba'],
                      'allowed_uses':source['allowed_uses'],'generator':generator}
        if 'asset_metadata'in source:descriptor['asset_metadata']=source['asset_metadata']
        return _prepare(descriptor, base, destination/'mesh', use, producer_context)
    if source['kind'] == 'ark3d':
        from .providers import prepare
        identity = hashlib.sha256(json.dumps(source['request'], sort_keys=True).encode()).hexdigest()
        raw = prepare(source, base, destination / 'producer' / identity,
                      **{k: v for k, v in producer_context.items() if k in ('ledger', 'budget', 'execute', 'counters')})
        model = source['request']['model']
        generator = {'model_provider': 'Hyper3D', 'model_family': 'Rodin', 'invocation_channel': 'Volcengine Ark',
                     'channel_model_id': model, 'model_documentation': 'https://docs.hyper3d.ai/en'} if model.startswith('hyper3d') else {
                     'model_provider': 'ByteDance' if model.startswith('seed3d') else 'unclassified',
                     'model_family': 'Seed3D' if model.startswith('seed3d') else 'unclassified',
                     'invocation_channel': 'Volcengine Ark', 'channel_model_id': model}
        descriptor = {**source['mesh_source'], 'kind': 'textured_glb', 'path': str(raw), 'generator': generator}
        if 'asset_metadata'in source:descriptor['asset_metadata']=source['asset_metadata']
        return _prepare(descriptor, base, destination / 'mesh', use, producer_context)
    if source['kind'] == 'libero_task':
        from .libero_source import export
        key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        task = destination / key
        if source.get('python') and not (task / 'source.json').exists():
            destination.mkdir(parents=True, exist_ok=True)
            request = destination / (key + '-request.json')
            write_json(request, {'settings': source['settings'], 'semantic_object': source['semantic_object']})
            # Preserve the venv entry symlink: resolving it would select the bare interpreter.
            python_path = (base / source['python']).absolute()
            if not python_path.is_file():
                raise WorkflowError('Benchmark Python entry does not exist')
            python = str(python_path)
            with (destination / (key + '.stdout.log')).open('w') as stream:
                subprocess.run([python, '-m', 'workflow.libero_source', '--request', str(request), '--output', str(task)],
                               check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        # Cache checks only need stdlib, preserving the separate benchmark/Torch runtime.
        export(task, source['settings'], source['semantic_object'])
        return str(task / 'source.json')
    original = (base / source['path']).resolve(strict=True)
    if not original.is_file():
        raise WorkflowError('Input must name a file')
    if source['kind'] == 'manifest':
        return str(original)
    if original.suffix.lower() != '.glb':
        raise WorkflowError('Raw mesh input requires a self-contained GLB')
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / 'asset.glb'
    shutil.copyfile(original, target)
    identity = {'bytes': target.stat().st_size, 'sha256': sha256(target)}
    allowed = source.get('allowed_uses')
    if not isinstance(allowed, list) or not allowed or any(not isinstance(v, str) or not v for v in allowed):
        raise WorkflowError('Raw input must declare allowed_uses')
    if use not in allowed:
        raise WorkflowError('Raw input use is not admitted')
    common = {'allowed_uses': allowed, 'mesh': 'asset.glb',
              'generator': source.get('generator', {'provider': 'user_supplied'}),
              'original_input': str(original)}
    if 'asset_metadata'in source:
        from .asset_metadata import validate_overrides
        validate_overrides(source['asset_metadata'])
        common['asset_metadata']=source['asset_metadata']
    if source['kind'] == 'solid_glb':
        if source.get('units') != 'm':
            raise WorkflowError('Solid GLB route requires explicit metre units')
        document = {**common, 'schema': 'gen2sim_mesh_source_v1', 'units': 'm',
                    'frame': 'glTF scene, +Y up', 'representation': 'solid_colour_mesh',
                    'rgba': source['rgba'], 'identity': identity}
    else:
        document = {**common, 'schema': 'gen2sim_textured_mesh_source_v1',
                    'representation': 'opaque_textured_mesh', 'source_units': source['units'],
                    'scale_provenance': source['scale_provenance'],
                    'functional_axis': source['functional_axis'], 'files': {'asset.glb': identity}}
    write_json(destination / 'source.json', document)
    return str(destination / 'source.json')


def _export(destination: Path, item: dict, graph_result: dict, outputs: dict, elapsed: float,
            evaluation: dict | None = None) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    rows = {n['id']: n for n in graph_result.get('nodes', graph_result.get('completed_nodes', []))
            if n['status'] in ('SUCCEEDED', 'CACHED') and 'artifact' in n}
    artifacts = {}
    for name, node in outputs.items():
        if node not in rows:
            continue
        record = rows[node]['artifact']
        source = Path(record['root'])
        target = destination / 'artifacts' / name
        shutil.copytree(source, target)
        # Selected exports retain the existing artifact member identities.
        for entry in record['files']:
            if sha256(member(target, entry['path'])) != entry['sha256']:
                raise WorkflowError(f'Exported member differs: {entry["path"]}')
        artifacts[name] = {'kind': record['kind'], 'path': target.relative_to(destination).as_posix(),
                           'allowed_uses': record['allowed_uses']}
    result = {'schema': 'gen2sim_job_item_result_v1', 'item_id': item['id'],
              'status': 'COMPLETED' if graph_result['status'] == 'PASS' else graph_result['status'],
              'elapsed_s': elapsed, 'input_configuration': item, 'artifacts': artifacts,
              'workflow_result': graph_result,
              'task_success': None,
              'task_success_scope': 'Reported by the selected evaluation consumer; job completion is execution status.'}
    if evaluation and evaluation['output'] in artifacts:
        report = member(destination / artifacts[evaluation['output']]['path'], evaluation['file'])
        evaluation_report = read_json(report)
        value = evaluation_report.get(evaluation['success_key'])
        incomplete_policy = (evaluation_report.get('schema') == 'gen2sim_policy_evaluation_v1'
                             and evaluation_report.get('status') == 'PARTIAL' and value is None
                             and evaluation['success_key'] in evaluation_report)
        if type(value) is not bool and not incomplete_policy:
            raise WorkflowError('Selected evaluator must report task success as a boolean')
        result['task_success'] = value
        result['task_success_scope'] = evaluation
        if evaluation_report.get('schema') == 'gen2sim_policy_evaluation_v1':
            result['evaluation_status'] = evaluation_report['status']
            result['evaluation_counts'] = {k: evaluation_report[k] for k in
                                           ('attempted_cases','completed_cases','successful_cases','failed_task_cases')}
    write_json(destination / 'result.json', result)
    return result


def run_job(path: str | Path, workspace: str | Path, *, execute_producers: bool = False,
            artifact_bindings: dict | None = None, item_ids: list[str] | None = None) -> dict:
    path = Path(path).resolve()
    document = job_document(path, item_ids=item_ids)
    workspace = Path(workspace).resolve()
    from .policy_pool import policy_workers
    from .gaussian_pool import gaussian_workers
    with job_lock(workspace),policy_workers(document.get('execution',{}).get('policy_worker_lifetime','request'),workspace/'policy-workers'/uuid4().hex)as pool,gaussian_workers(document.get('execution',{}).get('gaussian_worker_lifetime','request'),workspace/'gaussian-workers'/uuid4().hex)as gaussian_pool:
        def before_operation(operation):
            if pool is not None: pool.before_operation(operation)
            if gaussian_pool is not None: gaussian_pool.before_operation(operation)
        run_id = uuid4().hex
        batch = workspace / 'batches' / run_id
        batch.mkdir(parents=True)
        write_json(batch / 'job.json', document)
        rows = []
        item_results = []
        counters = {'create_requests': 0, 'query_requests': 0, 'download_requests': 0, 'planner_requests': 0}
        ledger = document.get('resources', {}).get('producer_ledger', str(workspace / 'provider-ledger.sqlite3'))
        producer_context = {'ledger': (path.parent / ledger).resolve(), 'budget': document.get('producer_budget', {}),
                            'execute': execute_producers, 'counters': counters}
        producer_context['artifact_bindings'] = artifact_bindings or {}
        for item in document['items']:
            started = time.monotonic()
            work = workspace / 'items' / item['id']
            work.mkdir(parents=True, exist_ok=True)
            # Never consult a previous batch's success flag; the engine owns input/config cache identity.
            graph_result = None
            phase = 'prepare_inputs'
            prepared_at = started
            latest = work / 'graph' / 'latest.json'
            previous_run = read_json(latest).get('run_id') if latest.exists() else None
            try:
                if pool is not None and any(v['kind']!='manifest'for v in item['inputs'].values()):pool.release()
                if gaussian_pool is not None and any(v['kind']not in ('manifest','queue_artifact')for v in item['inputs'].values()):gaussian_pool.release()
                inputs = {name: _prepare(value, path.parent, work / 'inputs' / name, document['workflow']['use'], producer_context)
                          for name, value in item['inputs'].items()}
                graph = _resolve(document['workflow'], inputs, document.get('resources', {}),
                                 {**document.get('parameters', {}), **item.get('parameters', {})})
                write_json(work / 'workflow.json', graph)
                prepared_at = time.monotonic()
                phase = 'execute_workflow'
                graph_result = execute(work / 'workflow.json', work / 'graph', operations(),
                    before_operation=before_operation if pool is not None or gaussian_pool is not None else None)
            except Exception as exc:
                if phase == 'execute_workflow':
                    # Only a failure written by this attempted execution is eligible.
                    if latest.exists():
                        candidate = read_json(latest)
                        if candidate.get('status') == 'FAILED' and candidate.get('run_id') != previous_run:
                            graph_result = candidate
                if graph_result is None:
                    state = 'PENDING' if isinstance(exc, ProducerPending) else ('BLOCKED' if isinstance(exc, ProducerBlocked) else 'FAILED')
                    graph_result = {'status': state, 'phase': phase,
                                    'error_type': type(exc).__name__, 'error': str(exc), 'completed_nodes': []}
                if phase == 'prepare_inputs':
                    prepared_at = time.monotonic()
            workflow_done = time.monotonic()
            exported = batch / item['id']
            try:
                result = _export(exported, item, graph_result, document['outputs'],
                                 time.monotonic() - started, document.get('evaluation'))
            except Exception as exc:
                exported.mkdir(parents=True, exist_ok=True)
                result = {'schema': 'gen2sim_job_item_result_v1', 'item_id': item['id'], 'status': 'FAILED',
                          'phase': 'export_result', 'error_type': type(exc).__name__, 'error': str(exc),
                          'elapsed_s': time.monotonic() - started, 'input_configuration': item,
                          'workflow_result': graph_result, 'task_success': None, 'artifacts': {}}
                write_json(exported / 'result.json', result)
            result['elapsed_s'] = time.monotonic() - started
            result['timing'] = {'prepare_s': prepared_at-started,
                                'workflow_s': workflow_done-prepared_at,
                                'export_s': time.monotonic()-workflow_done}
            write_json(exported / 'result.json', result)
            item_results.append(result)
            rows.append({'id': item['id'], 'status': result['status'],
                         'result': (exported / 'result.json').relative_to(workspace).as_posix(),
                         'executed': graph_result.get('executed', len(graph_result.get('completed_nodes', []))),
                         'cached': graph_result.get('cached', 0), 'elapsed_s': result['elapsed_s']})
            summary = {'schema': 'gen2sim_job_result_v1', 'run_id': run_id, 'items': rows,
                       'policy_worker_lifetime':document.get('execution',{}).get('policy_worker_lifetime','request'),
                       'policy_workers':str(pool.root.relative_to(workspace))if pool is not None else None,
                       'gaussian_worker_lifetime':document.get('execution',{}).get('gaussian_worker_lifetime','request'),
                       'gaussian_workers':str(gaussian_pool.root.relative_to(workspace))if gaussian_pool is not None else None,
                       'completed': sum(r['status'] == 'COMPLETED' for r in rows),
                       'failed': sum(r['status'] == 'FAILED' for r in rows),
                       'partial': sum(r['status'] == 'PARTIAL' for r in rows),
                       'pending': sum(r['status'] == 'PENDING' for r in rows),
                       'blocked': sum(r['status'] == 'BLOCKED' for r in rows),
                       'new_api_calls': counters['create_requests'] + counters['query_requests'] + counters['planner_requests'],
                       'producer_requests': dict(counters),
                       'status': 'RUNNING' if len(rows) < len(document['items']) else
                       ('COMPLETED' if all(r['status'] == 'COMPLETED' for r in rows) else
                        ('PENDING' if any(r['status'] == 'PENDING' for r in rows) and all(r['status'] in ('PENDING', 'COMPLETED') for r in rows) else 'PARTIAL'))}
            write_json(batch / 'result.json', summary)
            write_json(workspace / 'latest.json', summary)
        from .production_report import summarize
        write_json(batch / 'production-summary.json', summarize(document, summary, item_results))
        summary['production_summary'] = (batch / 'production-summary.json').relative_to(workspace).as_posix()
        write_json(batch / 'result.json', summary)
        write_json(workspace / 'latest.json', summary)
        return summary
