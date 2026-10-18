"""Independently verify downloaded paired windows and development predictions."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
RAW = ROOT / 'raw'
load = lambda name: json.loads((RAW / name).read_text(encoding='utf-8'))
manifest = load('paired-data-manifest.json')
inventory = json.loads((ROOT / 'data-inventory.json').read_text(encoding='utf-8'))
plan = load('pilot-plan.json')
with np.load(RAW / 'paired-data.npz') as archive:
    data = {key: archive[key] for key in archive.files}
assert hashlib.sha256((RAW / 'paired-data.npz').read_bytes()).hexdigest() == manifest['dataset_sha256']
assert data['source_states'].shape == (48, 123) and data['qpos'].shape == (48, 65)
assert data['proprio'].shape == (48, 8)
assert np.isfinite(data['proprio']).all()
np.testing.assert_array_equal(data['source_states'][:, 1:66], data['qpos'])
np.testing.assert_array_equal(data['source_states'][:, 0], data['time_s'])
np.testing.assert_allclose(data['time_s'] - data['frame_id'] * .05, .25, atol=1e-10)
assert len(set(zip(data['demo_id'], data['frame_id']))) == 48
assert set(data['demo_id'][data['split'] == 0]) == set(plan['train_demos']) == {0, 1}
assert set(data['demo_id'][data['split'] == 1]) == set(plan['validation_demos']) == {2, 3}
assert np.sum(data['split'] == 0) == np.sum(data['split'] == 1) == 24
for i, record in enumerate(manifest['records']):
    assert (record['demo'], record['frame']) == (data['demo_id'][i], data['frame_id'][i])
    length = inventory['demos'][f"demo_{record['demo']}"]['datasets']['actions']['shape'][0]
    assert 0 <= record['frame'] <= length - 8
    for key, expected in record['images'].items():
        assert data[key].shape == (48, 256, 256, 3) and data[key].dtype == np.uint8
        assert hashlib.sha256(data[key][i].tobytes()).hexdigest() == expected
stats = load('normalization-statistics.json')['action']
actions = data['actions_env'].copy()
actions[:, :, -1] = 1 - np.clip(actions[:, :, -1], 0, 1)
low, high = (np.asarray(stats[key], dtype=np.float32) for key in ('q01', 'q99'))
mask = np.asarray(stats['mask'], dtype=bool)
normalized = np.where(mask, np.clip(2 * (actions - low) / (high - low + 1e-8) - 1, -1, 1), actions)
np.testing.assert_allclose(normalized, data['actions_normalized'], atol=2e-6, rtol=0)
np.testing.assert_array_equal(normalized[:, :, -1], data['actions_normalized'][:, :, -1])
with np.load(RAW / 'validation-predictions.npz') as predictions:
    val = data['split'] == 1
    np.testing.assert_array_equal(predictions['labels'], data['actions_normalized'][val])
    for key in ['demo_id', 'frame_id']:
        np.testing.assert_array_equal(predictions[key], data[key][val])
    metrics = []
    for head in ['initial', 'native', 'gs']:
        for target in ['native', 'gs']:
            value = predictions[f'{head}_{target}']
            assert value.shape == (24, 8, 7) and np.isfinite(value).all()
            labels = predictions['labels']
            metrics.append({'head': head, 'target': target,
                'normalized_L1': float(np.mean(np.abs(value.astype(np.float64) - labels))),
                'gripper_accuracy': float(np.mean((value[:, :, -1] >= .5) == (labels[:, :, -1] >= .5)))})
remote = load('postvalidation.json')
for row in metrics:
    reference = next(r for r in remote['records'] if (r['head'], r['target']) == (row['head'], row['target']))
    for key in ['normalized_L1', 'gripper_accuracy']:
        assert abs(row[key] - reference[key]) < 1e-12
training = list(csv.DictReader((RAW / 'training.csv').open()))
validation = list(csv.DictReader((RAW / 'validation.csv').open()))
assert len(training) == 200 and len(validation) == 24
for arm in ['native', 'gs']:
    rows = [r for r in training if r['training_arm'] == arm]
    assert [int(r['optimizer_step']) for r in rows] == list(range(1, 101))
    assert all(np.isfinite(float(r[k])) and float(r[k]) > 0 for r in rows for k in ['normalized_L1_fp32', 'gradient_L2'])
    for step, head in [(0, 'initial'), (100, arm)]:
        for target in ['native', 'gs']:
            csv_row = next(r for r in validation if r['training_arm'] == arm and int(r['optimizer_step']) == step and r['target_observation'] == target)
            reference = next(r for r in metrics if r['head'] == head and r['target'] == target)
            for key in ['normalized_L1', 'gripper_accuracy']:
                assert abs(float(csv_row[key]) - reference[key]) < 1e-7
order = np.load(RAW / 'batch-order.npy')
np.testing.assert_array_equal(order, np.random.default_rng(plan['seed']).integers(0, 24, size=(100, 4)))
result = load('training-result.json')
assert {r['initial_numeric_identity'] for r in result['training_arms']} == {result['shared_initial_numeric_identity']}
assert len({r['final_numeric_identity'] for r in result['training_arms']}) == 2
assert all(r['maximum_parameter_update'] > 0 for r in result['training_arms'])
for row in remote['records']:
    if row['head'] == 'initial':
        assert row['source_prediction_max_abs'] == 0
report = {'status': 'PASS', 'paired_windows': 48, 'train_windows': 24, 'development_windows': 24,
    'image_hashes_verified': 192, 'finite_gradient_steps': 200, 'prediction_metrics_recomputed': metrics,
    'normalization_max_abs': float(np.max(np.abs(normalized - data['actions_normalized']))),
    'state_time_contract': 'time_s = 0.25 + 0.05 * frame_id; qpos = source_states[1:66]',
    'domain_changed_windows': {role: int(np.count_nonzero(np.any(data[f'native_{role}'] != data[f'gs_{role}'], axis=(1, 2, 3)))) for role in ['main', 'wrist']},
    'checkpoint_validation': 'Remote independent reload PASS; local evidence contains predictions and checkpoint locators',
    'interpretation': 'Both final heads increase development L1 versus initialization; training execution passes, benefit is unsupported',
    'scope': 'One seed; original physics; frozen VLM and proprio projector; action head only; pretrained source exposure inherited'}
(ROOT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
(ROOT / 'checkpoint-locators.json').write_text(json.dumps(remote['checkpoints'], indent=2) + '\n', encoding='utf-8')
print(json.dumps(report))
