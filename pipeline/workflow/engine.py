"""Python >=3.10; serial graph execution with transactional durable state."""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Callable
from uuid import uuid4


class WorkflowError(ValueError):
    """The graph or an artifact cannot satisfy its declared contract."""


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise WorkflowError(f'Expected a JSON object: {path}')
    return value


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def member(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise WorkflowError('Artifact member must be a nonempty relative POSIX path')
    target = root.joinpath(name).resolve()
    if Path(name).is_absolute() or '..' in Path(name).parts or not target.is_relative_to(root.resolve()):
        raise WorkflowError(f'Artifact member escapes its root: {name}')
    return target


def tree_identity(root: Path) -> list[dict]:
    return [{'path':p.relative_to(root).as_posix(), 'bytes':p.stat().st_size, 'sha256':sha256(p)}
            for p in sorted(root.rglob('*')) if p.is_file()]


@dataclass(frozen=True)
class Artifact:
    kind: str
    root: Path
    allowed_uses: tuple[str, ...]

    def describe(self) -> dict:
        return {'kind':self.kind, 'root':str(self.root.resolve()), 'allowed_uses':list(self.allowed_uses),
                'files':tree_identity(self.root)}


@dataclass(frozen=True)
class Context:
    base: Path
    output: Path
    use: str


@dataclass(frozen=True)
class NodeType:
    input_types: dict[str, str]
    output_type: str
    run: Callable[[dict, dict[str, Artifact], Context], Artifact]
    check_parameters: Callable[[dict], None]
    external_identity: Callable[[dict, Path], object] | None = None
    cacheable: bool = True


def validate(spec: dict, registry: dict[str, NodeType]) -> list[dict]:
    if spec.get('schema') != 'gen2sim_workflow_v1' or not isinstance(spec.get('use'), str):
        raise WorkflowError('Expected gen2sim_workflow_v1 and an explicit use')
    if spec.get('failure_policy', 'fail_fast') not in ('fail_fast', 'continue_independent'):
        raise WorkflowError('failure_policy must be fail_fast or continue_independent')
    rows = spec.get('nodes')
    if not isinstance(rows, list) or not rows:
        raise WorkflowError('A workflow needs at least one node')
    nodes = {}
    for row in rows:
        if not isinstance(row, dict) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', row.get('id', '')):
            raise WorkflowError('Node IDs must be lowercase identifiers')
        if row['id'] in nodes:
            raise WorkflowError(f'Duplicate node ID: {row["id"]}')
        if row.get('op') not in registry:
            raise WorkflowError(f'Unknown node operation: {row.get("op")}')
        op = registry[row['op']]
        if not isinstance(row.get('inputs'), dict) or set(row['inputs']) != set(op.input_types):
            raise WorkflowError(f'Input ports differ for {row["id"]}')
        if not isinstance(row.get('parameters'), dict):
            raise WorkflowError(f'Parameters must be an object for {row["id"]}')
        op.check_parameters(row['parameters'])
        nodes[row['id']] = row
    for row in rows:
        for port, dependency in row['inputs'].items():
            if not isinstance(dependency, str) or dependency not in nodes:
                raise WorkflowError(f'Missing dependency for {row["id"]}/{port}')
            actual = registry[nodes[dependency]['op']].output_type
            expected = registry[row['op']].input_types[port]
            if actual != expected:
                raise WorkflowError(f'Type mismatch for {row["id"]}/{port}: {actual} != {expected}')
    try:
        order = tuple(TopologicalSorter({k:set(v['inputs'].values()) for k,v in nodes.items()}).static_order())
    except CycleError as exc:
        raise WorkflowError('Workflow dependency cycle') from exc
    return [nodes[name] for name in order]


def _cached_artifact(document: dict, workspace: Path, expected_type: str, use: str) -> Artifact | None:
    root = Path(document['root'])
    if not root.is_relative_to(workspace / 'nodes'):
        raise WorkflowError('Cached output root is outside workspace nodes')
    if document['kind'] != expected_type or use not in document['allowed_uses']:
        raise WorkflowError('Cached artifact has an incompatible type/use')
    if not root.is_dir() or tree_identity(root) != document['files']:
        return None
    return Artifact(document['kind'],root,tuple(document['allowed_uses']))


def execute(spec_path: str | Path, workspace: str | Path, registry: dict[str, NodeType], *, before_operation=None) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = read_json(spec_path)
    order = validate(spec,registry)
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True,exist_ok=True)
    lock = workspace / 'execution.lock'
    try:
        descriptor = os.open(lock,os.O_CREAT | os.O_EXCL | os.O_WRONLY,0o600)
    except FileExistsError as exc:
        raise WorkflowError(f'Workspace has an active or interrupted execution: {lock}') from exc
    with os.fdopen(descriptor,'w') as stream:
        json.dump({'pid':os.getpid()},stream)
    try:
        return _execute(spec_path,spec,order,workspace,registry,before_operation)
    finally:
        lock.unlink()


def _execute(spec_path: Path, spec: dict, order: list[dict], workspace: Path,
             registry: dict[str, NodeType],before_operation=None) -> dict:
    run_id = uuid4().hex
    artifacts = {}
    events = []
    code_identity = {p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    with closing(sqlite3.connect(workspace / 'state.sqlite3')) as database:
        database.execute('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, status TEXT NOT NULL)')
        database.execute('CREATE TABLE IF NOT EXISTS nodes (run_id TEXT, node_id TEXT, fingerprint TEXT, '
                         'status TEXT, artifact TEXT, error TEXT, PRIMARY KEY(run_id,node_id))')
        database.execute('INSERT INTO runs VALUES (?,?)',(run_id,'RUNNING'))
        database.commit()
        active_node = None
        try:
            for row in order:
                node_started = time.monotonic()
                active_node = row['id']
                blocked = [name for name in row['inputs'].values() if name not in artifacts]
                if blocked:
                    events.append({'id':active_node,'op':row['op'],'status':'BLOCKED',
                                   'blocked_by':sorted(set(blocked))})
                    database.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?)',
                        (run_id,active_node,None,'BLOCKED',None,'Dependency output unavailable'))
                    database.commit()
                    continue
                try:
                    op = registry[row['op']]
                    inputs = {k:artifacts[v] for k,v in row['inputs'].items()}
                    if any(spec['use'] not in value.allowed_uses for value in inputs.values()):
                        raise WorkflowError(f'Input use is not admitted for {active_node}: {spec["use"]}')
                    content = {'op':row['op'],'parameters':row['parameters'],'use':spec['use'],
                               'inputs':{k:v.describe() for k,v in inputs.items()},'code':code_identity}
                    if op.external_identity:
                        content['external'] = op.external_identity(row['parameters'],spec_path.parent)
                    fingerprint = hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    identity_done = time.monotonic()
                    cached = database.execute('SELECT artifact FROM nodes WHERE fingerprint=? AND status IN (?,?) '
                                              'ORDER BY rowid DESC LIMIT 1',(fingerprint,'SUCCEEDED','CACHED')).fetchone() if op.cacheable else None
                    artifact = _cached_artifact(json.loads(cached[0]),workspace,op.output_type,spec['use']) if cached else None
                    cache_done = time.monotonic()
                    execution_s = 0.0
                    operation_started = operation_finished = None
                    if artifact is not None:
                        status = 'CACHED'
                    else:
                        database.execute('INSERT INTO nodes VALUES (?,?,?,?,?,?)',
                                         (run_id,active_node,fingerprint,'RUNNING',None,None))
                        database.commit()
                        directory = workspace / 'nodes' / active_node / run_id
                        directory.mkdir(parents=True,exist_ok=False)
                        operation_started = time.monotonic()
                        if before_operation is not None:before_operation(row['op'])
                        artifact = op.run(row['parameters'],inputs,Context(spec_path.parent,directory,spec['use']))
                        operation_finished = time.monotonic()
                        execution_s = operation_finished - operation_started
                        if artifact.kind != op.output_type or artifact.root.resolve() != directory.resolve():
                            raise WorkflowError(f'Node returned an invalid output type/root: {active_node}')
                        if spec['use'] not in artifact.allowed_uses:
                            raise WorkflowError(f'Output use is not admitted for {active_node}')
                        if inputs and not set(artifact.allowed_uses).issubset(set.intersection(*(set(v.allowed_uses) for v in inputs.values()))):
                            raise WorkflowError(f'Node escalated source use: {active_node}')
                        status = 'SUCCEEDED'
                    document = artifact.describe()
                    if not document['files']:
                        raise WorkflowError(f'Node produced an empty artifact: {active_node}')
                    database.execute('INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?,?)',
                                     (run_id,active_node,fingerprint,status,json.dumps(document),None))
                    database.commit()
                    artifacts[active_node] = artifact
                    events.append({'id':active_node,'op':row['op'],'status':status,'artifact':document,
                                   'timing':{'elapsed_s':time.monotonic()-node_started,
                                             'identity_s':identity_done-node_started,
                                             'cache_check_s':cache_done-identity_done,'execution_s':execution_s},
                                   **({'operation_interval_monotonic_s':[operation_started,operation_finished]}
                                      if operation_started is not None else {})})
                except Exception as exc:
                    if spec.get('failure_policy', 'fail_fast') != 'continue_independent':
                        raise
                    database.execute('INSERT OR REPLACE INTO nodes VALUES (?,?,?,?,?,?)',
                        (run_id,active_node,None,'FAILED',None,type(exc).__name__ + ': ' + str(exc)))
                    database.commit()
                    events.append({'id':active_node,'op':row['op'],'status':'FAILED',
                        'error_type':type(exc).__name__,'error':str(exc),
                        'timing':{'elapsed_s':time.monotonic()-node_started}})
            database.execute('UPDATE runs SET status=? WHERE id=?',('PARTIAL' if any(v['status'] in ('FAILED','BLOCKED') for v in events) else 'SUCCEEDED',run_id))
            database.commit()
        except Exception as exc:
            database.execute('UPDATE nodes SET status=?,error=? WHERE run_id=? AND node_id=?',
                             ('FAILED',type(exc).__name__ + ': ' + str(exc),run_id,active_node))
            database.execute('UPDATE runs SET status=? WHERE id=?',('FAILED',run_id))
            database.commit()
            failure = {'status':'FAILED','run_id':run_id,'node':active_node,
                       'error_type':type(exc).__name__,'error':str(exc),'completed_nodes':events}
            failed_runs = workspace / 'runs'
            failed_runs.mkdir(exist_ok=True)
            write_json(failed_runs / (run_id + '.json'),failure)
            write_json(workspace / 'latest.json',failure)
            raise
    result = {'status':'PARTIAL' if any(v['status'] in ('FAILED','BLOCKED') for v in events) else 'PASS',
              'run_id':run_id,'use':spec['use'],'nodes':events,
              'executed':sum(v['status']=='SUCCEEDED' for v in events),
              'cached':sum(v['status']=='CACHED' for v in events)}
    runs = workspace / 'runs'
    runs.mkdir(exist_ok=True)
    write_json(runs / (run_id + '.json'),result)
    write_json(workspace / 'latest.json',result)
    return result
