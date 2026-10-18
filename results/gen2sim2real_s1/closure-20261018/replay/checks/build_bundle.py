"""Assemble exact assets and selected recorded actions into a relocatable bundle."""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path, value): path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
def ref(path): return {'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--appearance', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source_root = Path(__file__).resolve().parent
    inventory = read(source_root / 'target-inventory.json')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = read(args.panel / 'protocol.json')
    (out / 'assets').mkdir()
    relocation = {}
    assets = {}
    for aid, identity in frozen['assets'].items():
        original = args.assets / aid
        assert sha(original / 'package.json') == identity['package_sha256']
        directory = out / 'assets' / aid
        shutil.copytree(original, directory)
        package = read(directory / 'package.json')
        shutil.copyfile(directory / 'package.json', directory / 'parent-package.json')
        wrapper = directory / package['provenance']['scene_wrapper']['path']
        shutil.copyfile(wrapper, directory / 'parent-wrapper.xml')
        tree = ET.parse(wrapper)
        changes = []
        for node in tree.getroot().iter():
            if 'file' not in node.attrib: continue
            old = node.get('file')
            local = directory / Path(old).name
            assert local.is_file(), old
            changes.append({'tag': node.tag, 'name': node.get('name'), 'old': old, 'new': local.name, 'sha256': sha(local)})
            node.set('file', local.name)
        tree.write(wrapper, encoding='unicode')
        before = ET.parse(directory / 'parent-wrapper.xml')
        after = ET.parse(wrapper)
        for old, new in zip(before.getroot().iter(), after.getroot().iter()):
            assert old.tag == new.tag
            a, b = dict(old.attrib), dict(new.attrib)
            a.pop('file', None); b.pop('file', None)
            assert a == b
        package['provenance']['scene_wrapper'] = ref(wrapper)
        package['provenance']['parent_research_package'] = ref(directory / 'parent-package.json')
        package['provenance']['variant'] = 'relative-wrapper-replay-v1'
        dump(directory / 'package.json', package)
        relocation[aid] = changes
        assets[aid] = {'package': f'assets/{aid}/package.json', 'parent_package_sha256': identity['package_sha256'], 'artifact_sha256': identity['artifact_sha256'], 'geometry_key': identity['geometry_key']}
    dump(out / 'relocation.json', relocation)
    pipeline = out / 'pipeline'
    shutil.copytree(args.panel / 'pipeline', pipeline)
    # Include only the source modules reachable from the real renderer contract.
    available = {p.stem: p for p in args.appearance.rglob('*.py') if not p.name.startswith('test_')}
    needed = ['gsplat_renderer', 'appearance_renderer', 'appearance_gsplat_artifact', 'asset_package']
    visited = set()
    while needed:
        name = needed.pop()
        if name in visited: continue
        visited.add(name)
        path = available[name]
        relative = path.relative_to(args.appearance)
        assert sha(path) == inventory['appearance_sources'][relative.as_posix()]
        target = pipeline / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file(): assert sha(target) == sha(path)
        else: shutil.copyfile(path, target)
        for node in ast.walk(ast.parse(path.read_text())):
            imports = [node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else [a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else []
            needed.extend(item for item in imports if item in available and item not in visited)
    runtime = out / 'runtime'
    runtime.mkdir()
    for name in ['bundle_runtime.py', 'replay_worker.py', 'run_replay.py', 'check_local.py']:
        shutil.copyfile(source_root / name, runtime / name)
    for name in ['state_capture.py']:
        shutil.copyfile(args.panel / name, runtime / name)
    (runtime / 'x2_swap.py').write_text(inventory['files']['x2_swap.py']['text'], encoding='utf-8')
    source = (args.panel / 'paired_runner.py').read_text()
    source = source.replace('ROOT=Path(__file__).resolve().parent', "BUNDLE=Path(__file__).resolve().parents[1]\nROOT=Path(os.environ['GEN2SIM_REPLAY_ROOT']).resolve()", 1)
    source = source.replace("sys.path.insert(0,str(ROOT/'pipeline'))", "sys.path.insert(0,str(BUNDLE/'pipeline'))", 1)
    source = source.replace("sys.path.insert(0,str(ROOT/'pipeline/appearance'))", "sys.path.insert(0,str(BUNDLE/'pipeline/appearance'))", 1)
    source = source.replace("sys.path[:0]=['/root/openvla-oft','/root/x2']", "sys.path[:0]=[P['external']['openvla_root'],str(BUNDLE/'runtime')]", 1)
    (runtime / 'paired_runner.py').write_text(source, encoding='utf-8')
    source = (args.panel / 'gs_service.py').read_text().replace('ROOT=Path(__file__).resolve().parent', "BUNDLE=Path(__file__).resolve().parents[1]\nROOT=Path(os.environ['GEN2SIM_REPLAY_ROOT']).resolve()", 1)
    source = source.replace("P=json.loads((ROOT/'protocol.json').read_text())", "P=json.loads((ROOT/'protocol.json').read_text())\nfrom bundle_runtime import load_bundle\nload_bundle(BUNDLE/'bundle.json',purpose='private_research_replay',expected_sha256=P['bundle_sha256'])", 1)
    (runtime / 'gs_service.py').write_text(source, encoding='utf-8')
    replay = out / 'replay'
    replay.mkdir()
    records = []
    rows = read(args.panel / 'panel/episodes.json')
    for row in rows:
        if row['state_id'] != 15: continue
        directory = args.panel / 'panel' / f"{row['asset']}_i15" / row['arm']
        assert sha(directory / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(directory / 'trajectory.npz') as values:
            data = {name: values[name] for name in ['actions', 'qpos', 'integration', 'qacc', 'policy_main', 'policy_wrist']}
        selections = np.unique([0, len(data['policy_main']) // 2, len(data['policy_main']) - 1])
        for role in ['main', 'wrist']: data['sample_' + role] = data.pop('policy_' + role)[selections]
        data['sample_steps'] = selections * 8
        with np.load(directory.parent / 'shared-state.npz') as initial:
            data['initial_integration'] = initial['integration']
            data['initial_qacc'] = initial['qacc']
        path = replay / f"{row['asset']}_{row['arm']}.npz"
        np.savez_compressed(path, **data)
        records.append({key: row[key] for key in ['asset', 'arm', 'state_id', 'success', 'policy_controls', 'trajectory_sha256', 'initial_complete_state_sha256']})
    assert len(records) == 4
    dump(replay / 'records.json', records)
    dump(out / 'panel-protocol.json', frozen)
    shutil.copyfile(source_root / 'README-bundle.md', out / 'README.md')
    document = {'schema': 'gen2sim2real_private_replay_bundle_v1', 'allowed_uses': ['private_research_replay'], 'public_release': 'HOLD',
                'assets': assets, 'task': 'libero_10/task0', 'replay_state': 15, 'replay_episodes': 4,
                'meaning': 'Recorded environment-action replay with native/GS rendering; policy success counts belong to the frozen20-episode source panel',
                'physics_runtime': inventory['versions'], 'source_initial_bank_sha256': read(args.panel / 'execution-freeze.json')['initial_state_sha256']['15'],
                'files': {p.relative_to(out).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in sorted(out.rglob('*')) if p.is_file()}}
    dump(out / 'bundle.json', document)
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(out).as_posix())
    print(json.dumps({'status': 'PASS', 'bundle': str(out), 'members': len(document['files']) + 1, 'manifest_sha256': sha(out / 'bundle.json'), 'archive_bytes': archive.stat().st_size, 'archive_sha256': sha(archive)}))

if __name__ == '__main__': main()
