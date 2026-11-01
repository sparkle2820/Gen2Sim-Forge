"""Persistent DeepSeek plan -> bounded Blender asset, independently reusable stages."""
from contextlib import closing
from decimal import Decimal
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sqlite3
import ssl
import subprocess
from uuid import uuid4

from .cad_plan import validate
from .engine import WorkflowError, read_json, sha256, write_json
from .providers import ProducerBlocked, ProducerPending, _amount, _glb


def validate_source(source: dict) -> None:
    if source.get('action') not in ('reuse', 'create'):
        raise WorkflowError('CAD producer action must be reuse or create')
    for name in ('asset_id', 'blender'):
        if not isinstance(source.get(name), str) or not source[name]:
            raise WorkflowError('CAD producer needs asset_id and Blender executable')
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,48}', source['asset_id']):
        raise WorkflowError('CAD asset_id must be a bounded identifier')
    uses=source.get('allowed_uses')
    if not isinstance(uses,list) or not uses or any(not isinstance(x,str) or not x for x in uses):
        raise WorkflowError('CAD producer needs explicit allowed_uses')
    if source.get('render_mode', 'asset') not in ('asset', 'preview', 'full'):
        raise WorkflowError('CAD render_mode must be asset, preview or full')
    if source['action'] == 'reuse':
        plan = source.get('plan', {})
        if not isinstance(plan.get('path'), str) or not re.fullmatch('[0-9a-f]{64}', plan.get('sha256', '')):
            raise WorkflowError('CAD plan replay needs path and SHA256')
    else:
        request = source.get('request')
        if (not isinstance(request, dict) or not isinstance(request.get('model'), str)
                or not re.fullmatch('[A-Za-z0-9._-]{1,100}', request['model'])
                or not isinstance(request.get('messages'), list) or not request['messages']):
            raise WorkflowError('DeepSeek planner requires model and messages')
        if (type(request.get('max_tokens')) is not int or not 1<=request['max_tokens']<=2048
                or request.get('response_format')!={'type':'json_object'}):
            raise WorkflowError('DeepSeek CAD planner requires bounded2048-token JSON-object output')


class DeepSeekTransport:
    def __init__(self, source: dict, base: Path):
        self.source, self.base = source, base

    def key(self) -> str:
        value = os.environ.get('DEEPSEEK_API_KEY')
        if value:
            return value
        if not isinstance(self.source.get('key_file'), str):
            raise ProducerBlocked('LOCAL_DEEPSEEK_CREDENTIAL_REQUIRED')
        values = []
        for line in (self.base/self.source['key_file']).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            name, separator, value = line.partition('=')
            if name != 'DEEPSEEK_API_KEY' or not separator or not value.strip():
                raise ProducerBlocked('LOCAL_DEEPSEEK_CREDENTIAL_FORMAT')
            values.append(value.strip())
        if len(values) != 1:
            raise ProducerBlocked('LOCAL_DEEPSEEK_CREDENTIAL_FORMAT')
        return values[0]

    def request(self, body: dict) -> tuple[int, dict]:
        key = self.key()
        connection = http.client.HTTPSConnection('api.deepseek.com', timeout=90, context=ssl.create_default_context())
        try:
            connection.request('POST', '/chat/completions', body=json.dumps(body).encode(),
                               headers={'Authorization': 'Bearer '+key, 'Content-Type': 'application/json'})
            response = connection.getresponse()
            raw = response.read(1024*1024+1)
            if len(raw) > 1024*1024 or key.encode() in raw:
                raise WorkflowError('PLANNER_RESPONSE_REJECTED')
            result = json.loads(raw)
            return response.status, result if isinstance(result, dict) else {}
        finally:
            key = ''
            connection.close()


def prepare_plan(source: dict, base: Path, output: Path, ledger: Path, budget: dict, execute: bool,
                 counters: dict, transport=None) -> tuple[Path, dict]:
    validate_source(source)
    if source['action'] == 'reuse':
        path = (base/source['plan']['path']).resolve(strict=True)
        if sha256(path) != source['plan']['sha256']:
            raise WorkflowError('CAD_PLAN_IDENTITY_DIFFERS')
        plan = validate(read_json(path))
        provenance = {'plan_origin': 'user_supplied_or_saved_plan', 'plan_sha256': sha256(path), 'planner': plan['planner']}
        if source.get('receipt'):
            receipt = source['receipt']
            record_path = (base/receipt['path']).resolve(strict=True)
            record = read_json(record_path)
            if (sha256(record_path) != receipt['sha256'] or record.get('status') != 'COMPLETED'
                    or record.get('spec_sha256') != sha256(path)):
                raise WorkflowError('CAD_PLANNER_RECEIPT_DIFFERS')
            provenance.update(plan_origin='completed_api_response', api_receipt_sha256=sha256(record_path),
                              requested_model=record.get('model_requested'), response_model=record.get('response_model'),
                              input_modality=record.get('modality', 'unreported'))
        return path, provenance
    body = source['request']
    identity = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger, isolation_level=None, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute('CREATE TABLE IF NOT EXISTS planner_requests (identity TEXT PRIMARY KEY, status TEXT, '
                   'reserved_usd TEXT, requests INTEGER, plan_path TEXT, plan_sha256 TEXT)')
        existing = db.execute('SELECT * FROM planner_requests WHERE identity=?', (identity,)).fetchone()
        if existing:
            if existing['status'] == 'READY':
                path = Path(existing['plan_path'])
                if path.is_file() and sha256(path) == existing['plan_sha256']:
                    validate(read_json(path))
                    return path, {'plan_origin': 'completed_api_response', 'plan_sha256': sha256(path), 'request_identity': identity}
                raise ProducerBlocked('SAVED_PLANNER_RESULT_MISSING_OR_CHANGED')
            raise ProducerPending('PLANNER_REQUEST_REQUIRES_RECONCILIATION')
        if not execute:
            raise ProducerPending('PRODUCER_EXECUTION_DISABLED')
        amount, limit = _amount(source.get('quote_usd')), _amount(budget.get('max_reserved_usd', 0))
        cap = budget.get('max_plan_requests', 0)
        if type(cap) is not int or cap < 0 or amount <= 0 or cap == 0 or amount > limit:
            raise ProducerBlocked('PLANNER_BUDGET_EXHAUSTED')
        client = transport or DeepSeekTransport(source, base)
        if transport is None:
            client.key()
        db.execute('BEGIN IMMEDIATE')
        try:
            existing = db.execute('SELECT * FROM planner_requests WHERE identity=?', (identity,)).fetchone()
            if existing:
                raise ProducerPending('PLANNER_REQUEST_REQUIRES_RECONCILIATION')
            rows = db.execute('SELECT requests,reserved_usd FROM planner_requests').fetchall()
            if sum(row['requests'] for row in rows) >= cap or sum((Decimal(row['reserved_usd']) for row in rows), Decimal(0))+amount > limit:
                raise ProducerBlocked('PLANNER_BUDGET_EXHAUSTED')
            db.execute('INSERT INTO planner_requests VALUES (?,?,?,?,?,?)', (identity, 'SUBMITTING', str(amount), 1, None, None))
            db.execute('COMMIT')
        except Exception:
            db.execute('ROLLBACK')
            raise
        counters['planner_requests'] = counters.get('planner_requests', 0)+1
        try:
            status, data = client.request(body)
            if status != 200:
                raise WorkflowError('PLANNER_HTTP_'+str(status))
            choice = data['choices'][0]
            if choice['finish_reason'] != 'stop':
                raise WorkflowError('PLANNER_INCOMPLETE_RESPONSE')
            text = choice['message']['content']
            if re.search(r'sk-[A-Za-z0-9_-]{16,}', text):
                raise WorkflowError('PLANNER_RESPONSE_REJECTED')
            plan = validate(json.loads(text))
            if plan['planner'] != body['model']:
                raise WorkflowError('PLANNER_MODEL_IDENTITY_DIFFERS')
            directory = output/identity
            directory.mkdir(parents=True, exist_ok=True)
            path = directory/'plan.json'
            write_json(path, plan)
            db.execute('UPDATE planner_requests SET status=?,plan_path=?,plan_sha256=? WHERE identity=?',
                       ('READY', str(path.resolve()), sha256(path), identity))
            return path, {'plan_origin': 'completed_api_response', 'plan_sha256': sha256(path), 'request_identity': identity}
        except Exception:
            db.execute('UPDATE planner_requests SET status=? WHERE identity=?', ('UNCERTAIN', identity))
            raise ProducerPending('PLANNER_RESPONSE_REQUIRES_RECONCILIATION') from None


def build_asset(plan_path: Path, source: dict, base: Path, output: Path) -> dict:
    plan = validate(read_json(plan_path))
    choices = [asset for asset in plan['assets'] if asset['id'] == source['asset_id']]
    if len(choices) != 1:
        raise WorkflowError('CAD_PLAN_ASSET_ABSENT')
    selected = dict(plan, assets=choices)
    binary = (base/source['blender']).absolute()
    if not binary.is_file():
        raise WorkflowError('BLENDER_EXECUTABLE_ABSENT')
    builder = Path(__file__).with_name('blender_builder.py')
    version = subprocess.run([str(binary), '--version'], capture_output=True, text=True, timeout=20, check=True).stdout.splitlines()[0]
    mode = source.get('render_mode', 'asset')
    identity = hashlib.sha256(json.dumps({'plan': selected, 'script': sha256(builder), 'blender': version,
                                         'mode': mode}, sort_keys=True).encode()).hexdigest()
    directory = output/identity
    receipt = directory/'build.json'
    if receipt.exists():
        saved = read_json(receipt)
        asset = directory/saved['asset_path']
        if (asset.is_file() and sha256(asset) == saved['asset_sha256']
                and all((directory/name).is_file() and sha256(directory/name)==digest for name,digest in saved['members'].items())):
            return {**saved, 'asset': asset, 'cache_hit': True}
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'selected-plan.json', selected)
    attempt = directory/('attempt-'+uuid4().hex)
    command = [str(binary), '--background', '--factory-startup', '--python', str(builder), '--',
               '--spec', str(directory/'selected-plan.json'), '--output', str(attempt)]
    if mode == 'asset':
        command.append('--asset-only')
    elif mode == 'preview':
        command.append('--preview-only')
    with (directory/(attempt.name+'.log')).open('w') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    run = read_json(attempt/'run-exit.json')
    asset = attempt/source['asset_id']/'asset.glb'
    _glb(asset)
    metadata = read_json(asset.parent/'manifest.json')
    if run['exit'] != 0 or metadata['asset_glb_sha256'] != sha256(asset):
        raise WorkflowError('BLENDER_OUTPUT_IDENTITY_DIFFERS')
    record = {'status': 'READY', 'asset_path': asset.relative_to(directory).as_posix(), 'asset_sha256': sha256(asset),
              'plan_sha256': sha256(plan_path), 'selected_plan_sha256': sha256(directory/'selected-plan.json'),
              'builder_sha256': sha256(builder), 'blender_version': version, 'render_mode': mode,
              'rendered_frames': run['frames'], 'rgba': choices[0]['color'], 'camera': selected['camera'],
              'members': {f.relative_to(directory).as_posix(): sha256(f) for f in attempt.rglob('*') if f.is_file()}}
    write_json(receipt, record)
    return {**record, 'asset': asset, 'cache_hit': False}


def prepare(source: dict, base: Path, output: Path, ledger: Path, budget: dict, execute: bool, counters: dict) -> dict:
    plan, provenance = prepare_plan(source, base, output/'plans', ledger, budget, execute, counters)
    built = build_asset(plan, source, base, output/'builds')
    return {**built, 'provenance': provenance}
