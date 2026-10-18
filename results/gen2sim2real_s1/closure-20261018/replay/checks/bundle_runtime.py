"""Resolve the private replay bundle and check its declared byte identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

PURPOSE = 'private_research_replay'

class BundleError(ValueError):
    """A bundle cannot satisfy the caller's declared use."""

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def member_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
        raise BundleError(f'Bundle member must be relative: {name}')
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root.resolve()):
        raise BundleError(f'Bundle member escapes its root: {name}')
    return target

def load_bundle(path: str | Path, *, purpose: str, expected_sha256: str | None = None) -> dict:
    path = Path(path).resolve()
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise BundleError('Bundle manifest identity differs')
    document = json.loads(path.read_text(encoding='utf-8'))
    if document.get('schema') != 'gen2sim2real_private_replay_bundle_v1':
        raise BundleError('Unknown replay bundle schema')
    if purpose != PURPOSE or document.get('allowed_uses') != [PURPOSE]:
        raise BundleError('Requested use is outside private_research_replay')
    if document.get('public_release') != 'HOLD':
        raise BundleError('Private replay bundle requires explicit public HOLD')
    if not document.get('assets') or not document.get('files'):
        raise BundleError('Replay bundle requires bound assets and files')
    root = path.parent
    for name, reference in document['files'].items():
        target = member_path(root, name)
        if not target.is_file() or target.stat().st_size != reference['bytes'] or file_sha256(target) != reference['sha256']:
            raise BundleError(f'Bundle member identity differs: {name}')
    for aid, item in document['assets'].items():
        package_path = member_path(root, item['package'])
        if item['package'] not in document['files']:
            raise BundleError(f'Unbound asset package: {aid}')
        package = json.loads(package_path.read_text())
        if package['asset_id'] != aid:
            raise BundleError(f'Asset identity differs: {aid}')
        for ref in [package['physics']['canonical_mesh'], package['physics']['mjcf'], *package['physics']['collision_hulls'], package['appearance']['artifact'], *[package['provenance'][key] for key in ['scene_wrapper', 'visual_mesh', 'source_texture', 'source_textured_visual', 'qa_report']]]:
            target = member_path(package_path.parent, ref['path'])
            key = target.relative_to(root).as_posix()
            expected = document['files'].get(key)
            if expected is None or expected['sha256'] != ref['sha256']:
                raise BundleError(f'Asset reference differs: {aid}/{ref["path"]}')
    return document
