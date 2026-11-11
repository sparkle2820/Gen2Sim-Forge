"""Typed, immutable Job exports for data-dependent queue consumers on one host."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

from .engine import (Artifact, NodeType, WorkflowError, member, read_json, sha256,
                     tree_identity, write_json)

KINDS = {'CalibratedObservations', 'GaussianAsset', 'SceneBundle', 'TexturedMeshAsset'}


def export_reference(workspace: Path, batch_id: str, item_id: str, output: str) -> dict:
    from .job import _identifier
    if (not isinstance(batch_id, str) or not re.fullmatch(r'[0-9a-f]{32}', batch_id)
            or not _identifier(item_id) or not _identifier(output)):
        raise WorkflowError('Explicit batch/item/output identities required for a Job export')
    workspace = workspace.resolve()
    batch = member(workspace, 'batches/' + batch_id)
    job_path, result_path = batch / 'job.json', member(batch, item_id + '/result.json')
    document, result = read_json(job_path), read_json(result_path)
    if (document.get('schema') != 'gen2sim_job_v1'
            or result.get('schema') != 'gen2sim_job_item_result_v1'
            or result['item_id'] != item_id):
        raise WorkflowError('Job export receipt identity differs')
    selected = result['artifacts'].get(output)
    if selected is None or output not in document['outputs']:
        raise WorkflowError('Selected Job export is unavailable')
    graph = result['workflow_result']
    nodes = graph.get('nodes', graph.get('completed_nodes', []))
    node = next((row for row in nodes if row['id'] == document['outputs'][output]), None)
    if not node or node['status'] not in ('SUCCEEDED', 'CACHED') or 'artifact' not in node:
        raise WorkflowError('Selected export node did not produce a usable artifact')
    artifact = node['artifact']
    if (selected['kind'] != artifact['kind'] or selected['allowed_uses'] != artifact['allowed_uses']
            or not artifact['files']):
        raise WorkflowError('Job export type/use identity differs')
    root = member(result_path.parent, selected['path'])
    return {'schema': 'gen2sim_job_export_ref_v1', 'workspace': str(workspace),
        'batch_id': batch_id, 'item_id': item_id, 'output': output,
        'kind': artifact['kind'], 'root': str(root), 'allowed_uses': artifact['allowed_uses'],
        'files': artifact['files'], 'job_sha256': sha256(job_path),
        'item_result_sha256': sha256(result_path)}


def available_exports(workspace: Path, summary: dict) -> dict:
    result = {}
    for row in summary['items']:
        item = read_json(member(workspace, row['result']))
        exports = {}
        for output in item.get('artifacts', {}):
            ref = export_reference(workspace, summary['run_id'], item['item_id'], output)
            if ref['kind'] in KINDS:
                exports[output] = ref
        if exports:
            result[item['item_id']] = exports
    return result


def checked(reference: dict, expected: str, use: str | None = None) -> Path:
    if reference.get('schema') != 'gen2sim_job_export_ref_v1' or reference.get('kind') != expected:
        raise WorkflowError('Job export artifact type differs from the selected consumer')
    current = export_reference(Path(reference['workspace']), reference['batch_id'],
                               reference['item_id'], reference['output'])
    if current != reference:
        raise WorkflowError('Frozen Job export receipt identity differs')
    if use is not None and use not in reference['allowed_uses']:
        raise WorkflowError('Job export use is not admitted')
    root = Path(reference['root'])
    for row in reference['files']:
        member(root, row['path'])
    if not root.is_dir() or tree_identity(root) != reference['files']:
        raise WorkflowError('Job export payload identity differs')
    return root


def parameters(value: dict) -> None:
    if set(value) != {'source'} or not isinstance(value['source'], str) or not value['source']:
        raise WorkflowError('Job artifact import needs one bound source reference')


def identity(expected: str):
    def read(parameters: dict, base: Path) -> object:
        source = (base / parameters['source']).resolve()
        reference = read_json(source)
        checked(reference, expected)
        return {'source_sha256': sha256(source), 'reference': reference}
    return read


def importer(expected: str):
    def copy(parameters: dict, inputs: dict, context) -> Artifact:
        reference = read_json((context.base / parameters['source']).resolve())
        root = checked(reference, expected, context.use)
        for row in reference['files']:
            target = member(context.output, row['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(member(root, row['path']), target)
        digest = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
        provenance = context.output / 'upstream_exports' / (digest + '.json')
        if provenance.exists() and read_json(provenance) != reference:
            raise WorkflowError('Upstream export provenance would be overwritten')
        provenance.parent.mkdir(parents=True, exist_ok=True)
        write_json(provenance, reference)
        return Artifact(expected, context.output, tuple(reference['allowed_uses']))
    return copy


def registry() -> dict:
    return {name: NodeType({}, kind, importer(kind), parameters, identity(kind))
            for name, kind in [('import_job_observations', 'CalibratedObservations'),
                               ('import_job_gaussian', 'GaussianAsset'),
                               ('import_job_scene', 'SceneBundle'),
                               ('import_job_textured_mesh', 'TexturedMeshAsset')]}
