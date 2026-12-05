"""Outcome-blind preparation and native Job materialization; consumers stay in Job."""
from pathlib import Path
import hashlib
import itertools
import json

from .proxy_selection import choose

METHODS = ('parameter_coverage', 'silhouette_priority', 'contact_coverage', 'shuffled_contact')
REQUIRED = ('suite', 'task_index', 'horizon', 'initial_state', 'seed', 'env_seed', 'scene', 'runtime')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def prepare(catalogs, plan, binding=None, outcomes=()):
    """Bindings are explicit configuration; outcome rows are joined only after choose()."""
    binding = binding or {}
    selections, denominator, requests, comparisons = [], [], {}, []
    seen = set()
    for label, catalog in catalogs:
        if label in seen:
            raise ValueError('Catalog labels must be distinct')
        seen.add(label)
        group = catalog.get('task_group', label)
        choices = {}
        # Preserve every catalog field: production choose rejects outcome leakage itself.
        for method in METHODS:
            result = choose(catalog, dict(plan, method=method))
            selections.append({'catalog': label, 'task_group': group, **result})
            choices[method] = result
        for left, right in itertools.combinations(METHODS, 2):
            a, b = set(choices[left]['selected_ids']), set(choices[right]['selected_ids'])
            comparisons.append({'catalog': label, 'left': left, 'right': right,
                                'overlap': sorted(a & b), 'left_only': sorted(a - b),
                                'right_only': sorted(b - a)})
        for row in sorted(catalog['candidates'], key=lambda x: x['id']):
            key = f"{label}/{row['id']}"
            config = {**binding.get('defaults', {}), **binding.get('groups', {}).get(group, {}),
                      **row.get('consumer_binding', {}), **binding.get('candidates', {}).get(key, {})}
            config.setdefault('scene', row.get('scene'))
            missing = [k for k in REQUIRED if config.get(k) is None]
            runtime = config.get('runtime')
            if not isinstance(runtime, dict) or not runtime.get('base_ref'):
                missing.append('runtime.base_ref')
            selected = [m for m in METHODS if row['id'] in choices[m]['selected_ids']]
            # Runtime, checkpoint reference, task, scene, state and seeds all participate.
            identity = {k: config.get(k) for k in REQUIRED}
            identity['checkpoint'] = config.get('checkpoint', (runtime or {}).get('base_ref') if isinstance(runtime, dict) else None)
            request_id = None
            if selected and not missing:
                encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
                request_id = hashlib.sha256(encoded).hexdigest()
                request = requests.setdefault(request_id, {'id': request_id, 'identity': identity,
                    'candidate_references': [], 'logical_slots': [], 'role': 'engineering_evaluation',
                    'run_enabled': False})
                request['candidate_references'].append(key)
                request['logical_slots'].extend({'candidate': key, 'method': m, 'cost': row['cost']} for m in selected)
            # Results are separate, untrusted observational attachments, never training labels.
            joined = [r for r in outcomes if r.get('id') == row['id'] and r.get('task_group') == group]
            denominator.append({'candidate': key, 'task_group': group, 'id': row['id'],
                'source': {k: row.get(k) for k in ('producer', 'model_family', 'channel', 'source_glb', 'source_glb_sha256')},
                'diagnostics': row.get('diagnostics', {}), 'selected_by': selected, 'cost': row['cost'],
                'scheduling_status': 'missing_binding' if missing else ('prepared' if selected else 'not_selected'),
                'missing_binding': sorted(set(missing)), 'consumer_request': request_id,
                'role': 'engineering_evaluation', 'observed_status': 'observed' if joined else 'unobserved',
                'observed_results': joined})
    return {'schema': 'gen2sim_selector_preparation_v1', 'run_enabled': False,
        'plan': plan, 'selections': selections, 'comparisons': comparisons,
        'candidates': denominator, 'consumer_requests': list(requests.values()),
        'prior_attempt_ledgers': binding.get('prior_attempt_ledgers', []),
        'summary': {'candidates': len(denominator), 'selection_lists': len(selections),
            'logical_selected_slots': sum(s['selected_count'] for s in selections),
            'logical_spend': sum(s['spent'] for s in selections),
            'unique_consumer_requests': len(requests),
            'missing_binding_candidates': sum(bool(c['missing_binding']) for c in denominator),
            'observed_candidates': sum(c['observed_status'] == 'observed' for c in denominator),
            'API_calls': 0, 'simulation_steps': 0, 'policy_queries': 0, 'training_updates': 0, 'GPU_jobs': 0}}



def materialize_job(prepared, output, references=()):
    """Bind unique prepared requests to the existing typed SceneBundle consumer."""
    from .engine import write_json
    from .job import job_document
    from .evaluation_contract import suite_horizons, validate_scene_task
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    requests = list(prepared['consumer_requests']) + list(references)
    items, identities = [], set()
    for request in requests:
        identity = request['identity']
        encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'))
        if encoded in identities:
            continue
        identities.add(encoded)
        if request.get('role') != 'engineering_evaluation':
            raise ValueError('Dispatch supports engineering_evaluation requests')
        profile = identity['runtime']
        limits = suite_horizons((Path(profile['openvla_root']) / 'experiments/robot/libero/run_libero_eval.py').read_text())
        if identity['horizon'] != limits[identity['suite']]:
            raise ValueError('Binding horizon differs from the original consumer horizon')
        scene = Path(identity['scene']).resolve()
        manifest = scene if scene.is_file() else scene / 'bundle.json'
        bundle = read(manifest)
        validate_scene_task(bundle, identity['suite'], identity['task_index'])
        if bundle['task'].get('policy_horizon_controls') != identity['horizon']:
            raise ValueError('Scene horizon differs from explicit binding')
        if identity.get('checkpoint') != profile['base_ref']:
            raise ValueError('Explicit checkpoint and runtime base_ref differ')
        name = 'request_' + hashlib.sha256(encoded.encode()).hexdigest()[:24]
        runtime = output / (name + '-runtime.json')
        write_json(runtime, profile)
        case = {k: identity[k] for k in ('suite','task_index','initial_state','seed','env_seed')}
        case.update(id=name, arm='base', observation_backend='native_mujoco')
        items.append({'id': name, 'inputs': {'scene': {'kind':'manifest','path':str(manifest)}},
                      'parameters': {'runtime':str(runtime),'cases':[case]}})
    if not items:
        raise ValueError('No complete selected request or explicit reference to dispatch')
    job = {'schema':'gen2sim_job_v1','execution':{'policy_worker_lifetime':'job'},
        'producer_budget':{'max_create_requests':0,'max_plan_requests':0},
        'workflow':{'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
            {'id':'scene','op':'import_bundle','inputs':{},'parameters':{'source':{'$input':'scene'}}},
            {'id':'evaluation','op':'evaluate_scene_policy','inputs':{'bundle':'scene'},
             'parameters':{'runtime':{'$parameter':'runtime'},'cases':{'$parameter':'cases'}}}]},
        'outputs':{'scene':'scene','evaluation':'evaluation'},
        'evaluation':{'output':'evaluation','file':'evaluation.json','success_key':'task_success'},'items':items}
    path=output/'job.json';write_json(path,job);job_document(path)
    return path
