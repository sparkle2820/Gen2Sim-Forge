"""Bounded Ark 3D producer: durable create reservation, explicit polling, local reuse."""
from __future__ import annotations

from contextlib import closing
from decimal import Decimal
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import ssl
import struct
from urllib.parse import urlsplit
import zipfile

from .engine import WorkflowError, sha256

HOST = 'ark.cn-beijing.volces.com'
TASKS = '/api/v3/contents/generations/tasks'
MAX_BYTES = 512 * 1024 * 1024


class ProducerPending(WorkflowError):
    """The producer needs a later poll or explicit network execution."""


class ProducerBlocked(WorkflowError):
    """The request is inadmissible or terminal; generation is not retried."""


def validate_source(source: dict) -> None:
    if source.get('action') not in ('reuse', 'resume', 'create'):
        raise WorkflowError('Ark producer action must be reuse, resume or create')
    body = source.get('request')
    if (not isinstance(body, dict) or not isinstance(body.get('model'), str)
            or not re.fullmatch(r'[A-Za-z0-9._-]{1,160}', body['model'])
            or not isinstance(body.get('content'), list) or not body['content']):
        raise WorkflowError('Ark producer requires a model and nonempty request content')
    if not isinstance(source.get('mesh_source'), dict):
        raise WorkflowError('Ark output requires explicit mesh_source frame/use metadata')
    if source.get('task_id') is not None and not re.fullmatch(r'cgt-[A-Za-z0-9_-]{4,120}', source['task_id']):
        raise WorkflowError('Invalid Ark task ID')
    if source['action'] == 'reuse':
        local = source.get('artifact', {})
        if not isinstance(local.get('path'), str) or not re.fullmatch(r'[0-9a-f]{64}', local.get('sha256', '')):
            raise WorkflowError('Local Ark reuse requires a GLB path and SHA256')


def _amount(value: object) -> Decimal:
    if type(value) not in (int, float):
        raise ProducerBlocked('BUDGET_REQUIRES_FINITE_NONNEGATIVE_CNY')
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ProducerBlocked('BUDGET_REQUIRES_FINITE_NONNEGATIVE_CNY')
    return amount


def _database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('CREATE TABLE IF NOT EXISTS requests (identity TEXT PRIMARY KEY, model TEXT, status TEXT, '
               'task_id TEXT, reserved_cny TEXT, create_requests INTEGER, artifact_path TEXT, artifact_sha256 TEXT)')
    return db


def _key(source: dict, base: Path) -> str:
    variable = source.get('key_env', 'ARK_API_KEY')
    value = os.environ.get(variable) if isinstance(variable, str) else None
    if value:
        return value
    if not isinstance(source.get('key_file'), str):
        raise ProducerBlocked('LOCAL_ARK_CREDENTIAL_REQUIRED')
    # Accept the existing private env/REST-example file without persisting its content.
    raw = (base / source['key_file']).read_text(encoding='utf-8-sig')
    candidates = set(re.findall(r'(?i)Authorization\s*:\s*Bearer\s+([^\s\x27\x22\\]+)', raw))
    for line in raw.splitlines():
        match = re.fullmatch(r'\s*(?:export\s+)?(?:ARK_API_KEY|API_KEY)\s*[:=]\s*[\x27\x22]?([A-Za-z0-9._-]{16,4096})[\x27\x22]?\s*', line)
        if match:
            candidates.add(match.group(1))
        elif re.fullmatch(r'[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', line.strip()):
            candidates.add(line.strip())
    if len(candidates) != 1:
        raise ProducerBlocked('LOCAL_ARK_CREDENTIAL_FORMAT')
    return candidates.pop()


class ArkTransport:
    """Fixed authenticated API host; asset URLs receive no Authorization header."""

    def __init__(self, source: dict, base: Path):
        self.source, self.base = source, base

    def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        connection = http.client.HTTPSConnection(HOST, timeout=45, context=ssl.create_default_context())
        try:
            payload = json.dumps(body).encode() if body is not None else None
            connection.request(method, path, body=payload,
                               headers={'Authorization': 'Bearer ' + _key(self.source, self.base),
                                        'Content-Type': 'application/json'})
            response = connection.getresponse()
            raw = response.read(10 * 1024 * 1024 + 1)
            if len(raw) > 10 * 1024 * 1024:
                raise WorkflowError('ARK_RESPONSE_TOO_LARGE')
            result = json.loads(raw)
            return response.status, result if isinstance(result, dict) else {}
        finally:
            connection.close()

    def download(self, url: str, target: Path) -> None:
        host, path = _asset_location(url)
        connection = http.client.HTTPSConnection(host, timeout=60, context=ssl.create_default_context())
        try:
            connection.request('GET', path)
            response = connection.getresponse()
            if response.status != 200:
                raise WorkflowError('ARK_ASSET_HTTP_FAILURE')
            size = 0
            with target.open('wb') as stream:
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_BYTES:
                        raise WorkflowError('ARK_ASSET_SIZE_LIMIT')
                    stream.write(block)
        finally:
            connection.close()


def _asset_location(url: str) -> tuple[str, str]:
    value = urlsplit(url)
    host = value.hostname or ''
    if (value.scheme != 'https' or value.username or value.password or value.port not in (None, 443)
            or not host.endswith(('.volces.com', '.volcengine.com'))):
        raise ProducerBlocked('ARK_ASSET_HOST_REJECTED')
    return host, value.path + ('?' + value.query if value.query else '')


def _glb(path: Path) -> None:
    with path.open('rb') as stream:
        header = stream.read(12)
    if len(header) != 12 or header[:4] != b'glTF' or struct.unpack('<II', header[4:]) != (2, path.stat().st_size):
        raise WorkflowError('ARK_OUTPUT_IS_NOT_GLB2')


def _unpack(blob: Path, target: Path) -> None:
    if zipfile.is_zipfile(blob):
        with zipfile.ZipFile(blob) as archive:
            choices = [entry for entry in archive.infolist() if not entry.is_dir() and entry.filename.lower().endswith('.glb')]
            if len(choices) != 1 or choices[0].file_size > MAX_BYTES:
                raise WorkflowError('ARK_ARCHIVE_REQUIRES_ONE_BOUNDED_GLB')
            with archive.open(choices[0]) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    else:
        shutil.copyfile(blob, target)
    _glb(target)


def prepare(source: dict, base: Path, output: Path, ledger: Path, budget: dict, execute: bool,
            counters: dict, transport: ArkTransport | None = None) -> Path:
    validate_source(source)
    if source['action'] == 'reuse':
        original = (base / source['artifact']['path']).resolve(strict=True)
        if sha256(original) != source['artifact']['sha256']:
            raise WorkflowError('ARK_LOCAL_ARTIFACT_IDENTITY_DIFFERS')
        _glb(original)
        return original
    body = source['request']
    identity = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    with closing(_database(ledger)) as db:
        state = db.execute('SELECT * FROM requests WHERE identity=?', (identity,)).fetchone()
        if state and source.get('task_id') and state['task_id'] != source['task_id']:
            raise ProducerBlocked('ARK_TASK_ID_CONFLICT')
        if state and state['artifact_path']:
            artifact = Path(state['artifact_path'])
            if artifact.is_file() and sha256(artifact) == state['artifact_sha256']:
                return artifact
        if not execute:
            raise ProducerPending('PRODUCER_EXECUTION_DISABLED')
        if state is None and source.get('task_id'):
            db.execute('INSERT OR IGNORE INTO requests VALUES (?,?,?,?,?,?,?,?)',
                       (identity, body['model'], 'QUEUED', source['task_id'], '0', 0, None, None))
            state = db.execute('SELECT * FROM requests WHERE identity=?', (identity,)).fetchone()
        client = transport or ArkTransport(source, base)
        if state is None:
            if source['action'] != 'create':
                raise ProducerBlocked('ARK_RESUME_REQUIRES_TASK_ID_OR_LEDGER')
            cap = budget.get('max_create_requests', 0)
            if type(cap) is not int or cap < 0:
                raise ProducerBlocked('INVALID_CREATE_REQUEST_CAP')
            amount = _amount(source.get('quote_cny'))
            limit = _amount(budget.get('max_reserved_cny', 0))
            if amount <= 0:
                raise ProducerBlocked('EXPLICIT_POSITIVE_CREATE_QUOTE_REQUIRED')
            if cap == 0 or amount > limit:
                raise ProducerBlocked('ARK_CREATE_BUDGET_EXHAUSTED')
            # Read credentials only after the request fits the declared budget.
            if transport is None:
                _key(source, base)
            db.execute('BEGIN IMMEDIATE')
            try:
                # Shared ledgers serialize reservations across workspaces.
                state = db.execute('SELECT * FROM requests WHERE identity=?', (identity,)).fetchone()
                if state is None:
                    all_rows = db.execute('SELECT reserved_cny,create_requests FROM requests').fetchall()
                    if sum(row['create_requests'] for row in all_rows) >= cap or sum((Decimal(row['reserved_cny']) for row in all_rows), Decimal(0)) + amount > limit:
                        raise ProducerBlocked('ARK_CREATE_BUDGET_EXHAUSTED')
                    db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)',
                               (identity, body['model'], 'SUBMITTING', None, str(amount), 1, None, None))
                db.execute('COMMIT')
            except Exception:
                db.execute('ROLLBACK')
                raise
            if state is None:
                counters['create_requests'] += 1
                try:
                    status, data = client.request('POST', TASKS, body)
                    task_id = data.get('id')
                    accepted = status in (200, 201, 202) and isinstance(task_id, str) and re.fullmatch(r'cgt-[A-Za-z0-9_-]{4,120}', task_id)
                    db.execute('UPDATE requests SET status=?,task_id=? WHERE identity=?',
                               ('QUEUED' if accepted else ('REJECTED' if 400 <= status < 500 else 'UNCERTAIN'), task_id if accepted else None, identity))
                except Exception:
                    db.execute('UPDATE requests SET status=? WHERE identity=?', ('UNCERTAIN', identity))
                    raise ProducerPending('ARK_CREATE_OUTCOME_UNCERTAIN') from None
                if not accepted and 400 <= status < 500:
                    raise ProducerBlocked('ARK_CREATE_REJECTED')
                raise ProducerPending('ARK_CREATE_SUBMITTED' if accepted else 'ARK_CREATE_REQUIRES_RECONCILIATION')
            state = db.execute('SELECT * FROM requests WHERE identity=?', (identity,)).fetchone()
        if state['status'] in ('FAILED', 'CANCELLED', 'REJECTED', 'UNAVAILABLE'):
            raise ProducerBlocked('ARK_TERMINAL_TASK_RECORDED')
        if not state['task_id']:
            raise ProducerPending('ARK_CREATE_OUTCOME_UNCERTAIN')
        counters['query_requests'] += 1
        try:
            status, data = client.request('GET', TASKS + '/' + state['task_id'])
        except Exception:
            raise ProducerPending('ARK_QUERY_TRANSPORT_FAILURE') from None
        if status != 200:
            if status == 404:
                db.execute('UPDATE requests SET status=? WHERE identity=?', ('UNAVAILABLE', identity))
                raise ProducerBlocked('ARK_TASK_NOT_FOUND_OR_EXPIRED')
            raise ProducerPending('ARK_QUERY_HTTP_' + str(status))
        if data.get('id') != state['task_id'] or data.get('model', body['model']) != body['model']:
            raise ProducerBlocked('ARK_QUERY_IDENTITY_DIFFERS')
        phase = data.get('status')
        if phase not in ('queued', 'running', 'succeeded', 'failed', 'cancelled'):
            raise ProducerPending('ARK_QUERY_STATUS_UNRECOGNIZED')
        db.execute('UPDATE requests SET status=? WHERE identity=?', (phase.upper(), identity))
        if phase in ('failed', 'cancelled'):
            raise ProducerBlocked('ARK_UPSTREAM_TASK_' + phase.upper())
        if phase != 'succeeded':
            raise ProducerPending('ARK_TASK_' + phase.upper())
        url = data.get('content', {}).get('file_url')
        if not isinstance(url, str):
            raise ProducerPending('ARK_SUCCEEDED_WITHOUT_ASSET_URL')
        _asset_location(url)
        output.mkdir(parents=True, exist_ok=True)
        blob, asset = output / 'original-download.bin', output / 'asset.glb'
        counters['download_requests'] += 1
        try:
            client.download(url, blob)
            _unpack(blob, asset)
        except Exception:
            raise ProducerPending('ARK_ASSET_DOWNLOAD_OR_FORMAT_FAILURE') from None
        db.execute('UPDATE requests SET status=?,artifact_path=?,artifact_sha256=? WHERE identity=?',
                   ('READY', str(asset.resolve()), sha256(asset), identity))
        return asset
