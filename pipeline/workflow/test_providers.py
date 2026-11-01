"""Scripted HTTP-boundary tests: no network requests or account credentials."""
import copy
import json
from pathlib import Path
import sqlite3
import struct

import pytest

from workflow.engine import WorkflowError, sha256, write_json
from workflow.providers import ProducerBlocked, ProducerPending, prepare


@pytest.fixture
def source():
    return {'kind': 'ark3d', 'action': 'create', 'quote_cny': 1.8,
            'request': {'model': 'hyper3d-gen2-260112', 'content': [{'type': 'text', 'text': 'test mug'}], 'seed': 42},
            'mesh_source': {'units': 'undeclared', 'allowed_uses': ['physics_diagnostic'],
                            'scale_provenance': 'Declared test prior',
                            'functional_axis': {'up': [0, 1, 0], 'frame': 'baked source scene',
                                                'status': 'declared_prior', 'evidence': 'Test prior'}}}


def counters():
    return {'create_requests': 0, 'query_requests': 0, 'download_requests': 0}


class Fake:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def request(self, method, path, body=None):
        self.calls.append((method, path))
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def download(self, url, target):
        # Structurally valid empty glTF container, strictly an HTTP-contract fixture.
        data = json.dumps({'asset': {'version': '2.0'}}).encode()
        data += b' ' * (-len(data) % 4)
        target.write_bytes(b'glTF' + struct.pack('<II', 2, 20 + len(data)) + struct.pack('<II', len(data), 0x4e4f534a) + data)


def call(tmp_path, source, client, *, execute=True, budget=None, counts=None):
    return prepare(source, tmp_path, tmp_path / 'output', tmp_path / 'ledger.sqlite3',
                   {'max_create_requests': 1, 'max_reserved_cny': 1.8} if budget is None else budget,
                   execute, counters() if counts is None else counts, client)


def test_disabled_producer_never_submits(source, tmp_path):
    client = Fake()
    with pytest.raises(ProducerPending, match='EXECUTION_DISABLED'):
        call(tmp_path, source, client, execute=False)
    assert client.calls == []


def test_create_resume_download_and_cached_reuse(source, tmp_path):
    signed = 'https://objects.volces.com/asset?signature=private-signed-value'
    client = Fake((200, {'id': 'cgt-test0001'}), (200, {'id': 'cgt-test0001', 'status': 'running'}),
                  (200, {'id': 'cgt-test0001', 'status': 'succeeded', 'content': {'file_url': signed}}))
    counts = counters()
    with pytest.raises(ProducerPending, match='CREATE_SUBMITTED'):
        call(tmp_path, source, client, counts=counts)
    with pytest.raises(ProducerPending, match='TASK_RUNNING'):
        call(tmp_path, source, client, counts=counts)
    path = call(tmp_path, source, client, counts=counts)
    assert path.is_file()
    assert call(tmp_path, source, client, execute=False, counts=counts) == path
    assert counts == {'create_requests': 1, 'query_requests': 2, 'download_requests': 1}
    assert [m for m, _ in client.calls] == ['POST', 'GET', 'GET']
    assert b'private-signed-value' not in (tmp_path / 'ledger.sqlite3').read_bytes()


def test_uncertain_create_is_never_automatically_resubmitted(source, tmp_path):
    client = Fake(TimeoutError('possibly accepted; arbitrary sensitive server text'))
    for _ in range(2):
        with pytest.raises(ProducerPending, match='OUTCOME_UNCERTAIN'):
            call(tmp_path, source, client)
    assert [m for m, _ in client.calls] == ['POST']


def test_shared_ledger_caps_distinct_requests(source, tmp_path):
    client = Fake((200, {'id': 'cgt-test0001'}))
    with pytest.raises(ProducerPending):
        call(tmp_path, source, client)
    other = copy.deepcopy(source)
    other['request']['seed'] = 43
    with pytest.raises(ProducerBlocked, match='BUDGET_EXHAUSTED'):
        call(tmp_path, other, client)
    assert len(client.calls) == 1


def test_rejected_create_is_terminal(source, tmp_path):
    client = Fake((400, {'error': {'message': 'arbitrary server content'}}))
    with pytest.raises(ProducerBlocked, match='CREATE_REJECTED'):
        call(tmp_path, source, client)
    with pytest.raises(ProducerBlocked, match='TERMINAL_TASK'):
        call(tmp_path, source, client)
    assert len(client.calls) == 1


def test_attached_expired_task_blocks_without_creating(source, tmp_path):
    source.update(action='resume', task_id='cgt-test0001')
    client = Fake((404, {}))
    with pytest.raises(ProducerBlocked, match='NOT_FOUND_OR_EXPIRED'):
        call(tmp_path, source, client)
    with pytest.raises(ProducerBlocked, match='TERMINAL_TASK'):
        call(tmp_path, source, client)
    assert client.calls == [('GET', '/api/v3/contents/generations/tasks/cgt-test0001')]


def test_download_host_is_checked_before_transport(source, tmp_path):
    source.update(action='resume', task_id='cgt-test0001')
    client = Fake((200, {'id': 'cgt-test0001', 'status': 'succeeded', 'content': {'file_url': 'https://invalid.example/result'}}))
    with pytest.raises(ProducerBlocked, match='HOST_REJECTED'):
        call(tmp_path, source, client)


def test_zero_budget_submits_nothing(source, tmp_path):
    client = Fake()
    with pytest.raises(ProducerBlocked, match='BUDGET_EXHAUSTED'):
        call(tmp_path, source, client, budget={})
    assert not client.calls


def test_local_reuse_checks_identity_without_requests(source, tmp_path):
    client = Fake()
    asset = tmp_path / 'original.glb'
    client.download('unused', asset)
    source.update(action='reuse', artifact={'path': 'original.glb', 'sha256': sha256(asset)})
    assert call(tmp_path, source, client, execute=False) == asset
    source['artifact']['sha256'] = '0' * 64
    with pytest.raises(WorkflowError, match='IDENTITY_DIFFERS'):
        call(tmp_path, source, client)


def test_cached_task_cannot_be_rebound_to_another_task_id(source, tmp_path):
    source.update(action='resume', task_id='cgt-test0001')
    client = Fake((200, {'id': 'cgt-test0001', 'status': 'succeeded',
                         'content': {'file_url': 'https://objects.volces.com/asset'}}))
    call(tmp_path, source, client)
    source['task_id'] = 'cgt-test0002'
    with pytest.raises(ProducerBlocked, match='TASK_ID_CONFLICT'):
        call(tmp_path, source, client)


def test_zip_result_preserves_glb_bytes_and_rejects_ambiguous_outputs(tmp_path):
    import zipfile
    from workflow.providers import _unpack
    raw = tmp_path / 'source.glb'
    Fake().download('unused', raw)
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.write(raw, 'nested/model.glb')
    output = tmp_path / 'output.glb'
    _unpack(archive, output)
    assert raw.read_bytes() == output.read_bytes()
    with zipfile.ZipFile(archive, 'a') as z:
        z.write(raw, 'another.glb')
    with pytest.raises(WorkflowError, match='REQUIRES_ONE_BOUNDED_GLB'):
        _unpack(archive, output)


def test_pending_item_does_not_prevent_following_local_input(source, tmp_path):
    import trimesh
    from workflow.job import run_job
    raw = tmp_path / 'box.glb'
    raw.write_bytes(trimesh.Scene(trimesh.creation.box()).export(file_type='glb'))
    source['mesh_source'] = {'units': 'm', 'rgba': [1, 1, 1, 1], 'allowed_uses': ['physics_diagnostic']}
    value = {'schema': 'gen2sim_job_v1', 'outputs': {'mesh': 'mesh'}, 'workflow': {
        'schema': 'gen2sim_workflow_v1', 'use': 'physics_diagnostic', 'nodes': [
            {'id': 'mesh', 'op': 'import_mesh', 'inputs': {}, 'parameters': {
                'source': {'$input': 'asset'}, 'scale': 1, 'T_asset_source': [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}}]},
        'items': [{'id': 'remote', 'inputs': {'asset': source}},
                  {'id': 'local', 'inputs': {'asset': {'kind': 'solid_glb', 'path': 'box.glb', 'units': 'm',
                                                     'rgba': [1,1,1,1], 'allowed_uses': ['physics_diagnostic']}}}]}
    write_json(tmp_path / 'job.json', value)
    result = run_job(tmp_path / 'job.json', tmp_path / 'run')
    assert (result['completed'], result['pending'], result['failed']) == (1, 1, 0)
    assert result['status'] == 'PENDING' and result['new_api_calls'] == 0
