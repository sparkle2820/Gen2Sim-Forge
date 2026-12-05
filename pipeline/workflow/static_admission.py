"""Scene static admission (no-op settle after the evaluator's wait) as a workflow node, observation mode.

Post-wait static scene admission rule (canonical definition):
load the task as the evaluator does (environment seed 0, reset, generated scene XML, set_init_state), run 50 no-op
controls with the gripper held open, and measure each object's largest displacement over controls 11..50 relative
to control 10. A state passes when every object stays within 2 cm and the original predicate stays false.

Observation mode records what the rule would block and never stops the graph; only execution errors raise.
With native_control the same states also run without the scene, so a failure can be attributed to the generated
slot or to an original object.
Asset-level gates (pipeline/assets/asset_gates.py) drop an object in its own frame and cannot see a placement-pose
tip-over; this node is the scene-level complement.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SETTLE_CONTROLS = 50
WAIT_CONTROLS = 10
LIMIT_M = 0.02
NOOP = [0, 0, 0, 0, 0, 0, -1]
ADMIT_FRACTION = 0.9   # >= 45 of 50 states
DEFECT_FRACTION = 0.5  # < 25 of 50 states
SCHEMA = 'gen2sim_static_admission_v1'


def classify(passed, total):
    if total <= 0:
        raise ValueError('No states were checked')
    if passed >= ADMIT_FRACTION * total:
        return 'admitted'
    return 'scene_defect' if passed < DEFECT_FRACTION * total else 'partial'


def attribute(scene_rows, native_rows, slots):
    """Why each failing state failed: the generated slot moved, only original objects moved, or the predicate
    held without any action. native_also_failed counts failing states that fail without the scene too."""
    native = {r['state']: r for r in native_rows or []}
    counts = {'generated_slot': 0, 'other_object_only': 0, 'noop_success_only': 0, 'native_also_failed': 0}
    for row in scene_rows:
        if row['passed']:
            continue
        over = [k for k, v in row['max_displacement_after_wait_m'].items() if v > LIMIT_M]
        if any(k in slots for k in over):
            counts['generated_slot'] += 1
        elif over:
            counts['other_object_only'] += 1
        elif row['first_noop_success_control'] is not None:
            counts['noop_success_only'] += 1
        if row['state'] in native and not native[row['state']]['passed']:
            counts['native_also_failed'] += 1
    return counts


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _verify_members(scene, bundle):
    bad = [n for n, f in bundle['files'].items()
           if (scene / n).stat().st_size != f['bytes'] or _digest(scene / n) != f['sha256']]
    if bad:
        raise ValueError(f'Scene members differ from bundle.json: {bad[:3]}')
    return len(bundle['files'])


def _load(env, scene, bundle, seed=0):
    """Same order as policy_evaluation.episode and R105: seed, reset, optional generated XML."""
    import xml.etree.ElementTree as ET
    env.seed(seed)
    env.reset()
    if scene is None:
        return
    tree = ET.parse(scene / bundle['mjcf'])
    for node in tree.getroot().iter():
        if 'file' in node.attrib:
            path = (scene / node.get('file')).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            node.set('file', str(path))
    for binding in bundle.get('asset_bindings', []):
        obj = env.env.objects_dict[binding['slot']]
        prefix = obj.naming_prefix
        for key, attribute in (('contact_geoms', '_contact_geoms'), ('visual_geoms', '_visual_geoms')):
            if any(not name.startswith(prefix) for name in binding[key]):
                raise ValueError('Bound geometry names differ from the task object prefix')
            setattr(obj, attribute, [name[len(prefix):] for name in binding[key]])
    env.reset_from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))


def _positions(env):
    inner = env.env
    return {name: inner.sim.data.body_xpos[inner.sim.model.body_name2id(obj.root_body)].copy()
            for name, obj in inner.objects_dict.items()}


def _measure(env):
    import numpy as np
    success_at_set = bool(env.env._check_success())
    first_success = 0 if success_at_set else None
    reference = maxima = None
    for control in range(1, SETTLE_CONTROLS + 1):
        env.step(NOOP)
        if bool(env.env._check_success()) and first_success is None:
            first_success = control
        if control == WAIT_CONTROLS:
            reference = _positions(env)
            maxima = {name: 0.0 for name in reference}
        elif control > WAIT_CONTROLS:
            current = _positions(env)
            for name in reference:
                maxima[name] = max(maxima[name], float(np.linalg.norm(current[name] - reference[name])))
    worst = max(maxima, key=maxima.get)
    return {'max_displacement_after_wait_m': maxima, 'worst_object': worst,
            'worst_post_wait_displacement_m': maxima[worst], 'first_noop_success_control': first_success,
            'passed': maxima[worst] <= LIMIT_M and first_success is None}


def _check_state(env, scene, bundle, state):
    import numpy as np
    _load(env, scene, bundle)
    env.set_init_state(state)
    images = [n for n, o in env.env._observables.items() if o.modality == 'image' and o.is_enabled()]
    for name in images:
        env.env.modify_observable(name, 'enabled', False)
    try:
        row = _measure(env)
    finally:
        for name in images:
            env.env.modify_observable(name, 'enabled', True)
    row['state_sha256'] = hashlib.sha256(np.asarray(state).tobytes()).hexdigest()
    return row


def run(request):
    """Worker entry, in the evaluator's environment (LIBERO's benchmark module needs torch to read init states)."""
    import numpy as np
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env
    scene = Path(request['scene'])
    bundle = json.loads((scene / 'bundle.json').read_text())
    suite_name, index = bundle['task']['suite'], bundle['task']['index']
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(index)
    published = np.asarray(suite.get_task_init_states(index))
    states = list(range(len(published))) if request['states'] == 'published' else list(request['states'])
    if any(type(s) is not int or not 0 <= s < len(published) for s in states):
        raise ValueError('States must be published initial-state indices')
    members = _verify_members(scene, bundle)
    slots = sorted(b['slot'] for b in bundle.get('asset_bindings', []))
    cells = {}
    for name, root in (('scene', scene), ('native', None)) if request['native_control'] else (('scene', scene),):
        env, _ = get_libero_env(task, 'openvla', resolution=256, renderer='mujoco')
        try:
            rows = [dict(_check_state(env, root, bundle, published[s]), state=s) for s in states]
        finally:
            env.close()
        passed = sum(r['passed'] for r in rows)
        cells[name] = {'rows': rows, 'passed': passed, 'states': len(rows), 'verdict': classify(passed, len(rows))}
    report = {
        'schema': SCHEMA, 'status': 'PASS', 'mode': 'observe',
        'rule': {'source': 'R105 post-wait admission', 'settle_controls': SETTLE_CONTROLS, 'wait_controls': WAIT_CONTROLS,
                 'max_post_wait_displacement_m': LIMIT_M, 'noop_action': NOOP, 'env_seed': 0,
                 'admit_fraction': ADMIT_FRACTION, 'defect_fraction': DEFECT_FRACTION},
        'scene_bundle_sha256': _digest(scene / 'bundle.json'), 'scene_members_verified': members,
        'task': {'suite': suite_name, 'index': index}, 'generated_slots': slots, 'cells': cells,
        'attribution': attribute(cells['scene']['rows'], cells.get('native', {}).get('rows'), slots),
        'would_block': cells['scene']['verdict'] != 'admitted',
        'scope': 'No-op settle stability in the task placement pose; not grasp, collision fidelity or policy outcome',
    }
    out = Path(request['output'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'static-admission.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


# ---------- workflow node ----------

def _parameters(p):
    from .engine import WorkflowError
    if not set(p) <= {'runtime', 'states', 'native_control', 'mode'} or not isinstance(p.get('runtime'), str):
        raise WorkflowError('Static admission requires a runtime profile and only states/native_control/mode')
    states = p.get('states', 'published')
    if states != 'published' and (not isinstance(states, list) or not states
                                  or any(type(s) is not int or s < 0 for s in states) or len(set(states)) != len(states)):
        raise WorkflowError("states must be 'published' or a nonempty list of distinct state indices")
    if type(p.get('native_control', True)) is not bool:
        raise WorkflowError('native_control must be boolean')
    if p.get('mode', 'observe') != 'observe':
        raise WorkflowError('Only observation mode is available: the rule records and never blocks')


def _identity(p, base):
    from .engine import sha256
    return {'profile': sha256((base / p['runtime']).resolve()), 'rule_source': sha256(Path(__file__))}


def check_static_admission(p, inputs, context):
    from .consumer_nodes import runtime_profile
    from .engine import Artifact, WorkflowError, read_json, write_json
    from .nodes import _bundle
    source = inputs['bundle']
    _bundle(source, context.use)
    profile = runtime_profile(context.base / p['runtime'])
    request = {'scene': str(source.root.resolve()), 'states': p.get('states', 'published'),
               'native_control': p.get('native_control', True), 'output': str(context.output)}
    write_json(context.output / 'request.json', request)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='',
               PYTHONPATH=os.pathsep.join([profile['pipeline_root'], profile['openvla_root'], profile['libero_root']]))
    with (context.output / 'worker.log').open('w') as log:
        code = subprocess.run([profile['python'], '-m', 'workflow.static_admission', str(context.output / 'request.json')],
                              stdout=log, stderr=subprocess.STDOUT, env=env, timeout=7200).returncode
    if code or read_json(context.output / 'static-admission.json')['status'] != 'PASS':
        raise WorkflowError(f'Static admission worker failed; see {context.output / "worker.log"}')
    return Artifact('StaticAdmission', context.output, source.allowed_uses)


def registry():
    from .engine import NodeType
    return {'check_static_admission': NodeType({'bundle': 'SceneBundle'}, 'StaticAdmission', check_static_admission,
                                               _parameters, _identity, cacheable=False)}


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python -m workflow.static_admission REQUEST_JSON')
    report = run(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps({'verdict': report['cells']['scene']['verdict'], 'passed': report['cells']['scene']['passed'],
                      'would_block': report['would_block'], 'attribution': report['attribution']}))
