"""Check recovered execution identities and run the captured original predicate."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parent
raw = root / 'raw'
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
sha = lambda b: hashlib.sha256(b).hexdigest()
protocol = read(raw / 'protocol.json')
freeze = read(raw / 'execution-freeze.json')
assert freeze['status'] == 'PASS'
assert sha((raw / 'protocol.json').read_bytes()) == freeze['protocol_sha256']
assert freeze['checkpoint'] == protocol['checkpoint_expected']
assert len(freeze['checkpoint']) == 129
staged = '/root/gen2sim2real_proprio_20261018/run01/'
checked = {}
for path, expected in freeze['source_identities'].items():
    if path.startswith(staged):
        local = raw / path.removeprefix(staged)
        assert sha(local.read_bytes()) == expected
        checked[path] = expected
inventory = read(root / 'inventory.json')
sources = root / 'original-sources'
sources.mkdir(exist_ok=True)
for path in freeze['source_identities']:
    if path.startswith(staged):
        continue
    entry = inventory['files'][path]
    payload = entry['text'].encode()
    assert sha(payload) == entry['sha256'] == freeze['source_identities'][path]
    (sources / Path(path).name).write_bytes(payload)
    checked[path] = sha(payload)
status = read(root / 'status-complete.json')
bddl = status['task_BDDL']['text']
old_bddl = (root.parent / 'closure-20261015/protocol/task0.bddl').read_text(encoding='utf-8-sig')
assert sha(bddl.encode()) == sha(old_bddl.encode())
(sources / 'task0.bddl').write_text(bddl, encoding='utf-8')
tree = ast.parse((sources / 'site_object.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SiteObject')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'in_box')
scope = {'np': np}
exec(compile(ast.Module(body=[method], type_ignores=[]), 'captured_site_object.py', 'exec'), scope)
count = 0
for trace in sorted((raw / 'panel').glob('*/*/trace.jsonl')):
    for line in trace.read_text().splitlines():
        r = json.loads(line)
        if r['kind'] != 'in_box':
            continue
        result = scope['in_box'](
            SimpleNamespace(size=np.asarray(r['size_half_extent'])),
            np.asarray(r['position']), np.asarray(r['rotation']), np.asarray(r['other_position']),
        )
        assert bool(result) == r['official_result']
        count += 1
assert count == read(root / 'validation.json')['predicate_calls']
decoded = read(raw / 'decoded-video-validation.json')
assert decoded['status'] == 'PASS' and decoded['videos'] == 20
output = {
    'status': 'PASS', 'checkpoint_files': len(freeze['checkpoint']),
    'recovered_source_identities': checked, 'task_BDDL_lf_sha256': sha(bddl.encode()),
    'task_BDDL_matches_previous_frozen_task': True, 'captured_original_predicate_calls': count,
    'captured_original_predicate_disagreements': 0, 'decoded_videos': decoded['videos'],
}
(root / 'input-validation.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: v for k, v in output.items() if k != 'recovered_source_identities'}))
