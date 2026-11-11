"""CLI: PYTHONPATH=pipeline python -m workflow validate|run|nodes."""
import argparse
import json
from pathlib import Path
from .engine import execute, read_json, validate
from .nodes import registry

parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(dest='command',required=True)
check = sub.add_parser('validate')
check.add_argument('spec',type=Path)
run = sub.add_parser('run')
run.add_argument('spec',type=Path)
run.add_argument('--workspace',required=True,type=Path)
job_check = sub.add_parser('validate-job')
job_check.add_argument('spec', type=Path)
job_run = sub.add_parser('run-job')
job_run.add_argument('spec', type=Path)
job_run.add_argument('--workspace', required=True, type=Path)
job_run.add_argument('--execute-producers', action='store_true', help='Enable producer HTTP calls within the explicit ledger/budget')
cpu_run = sub.add_parser('run-cpu-batch', help='Prepare local CPU items in bounded isolated processes')
cpu_run.add_argument('spec', type=Path)
cpu_run.add_argument('--workspace', required=True, type=Path)
cpu_run.add_argument('--max-workers', type=int, default=1)
cpu_run.add_argument('--item-timeout-s', type=float, default=7200.)
production_report = sub.add_parser('summarize-job', help='Read one frozen Job batch without rerunning producers or consumers')
production_report.add_argument('workspace', type=Path)
production_report.add_argument('--result', type=Path, help='Batch result path within the workspace; default latest.json')
production_report.add_argument('--output', required=True, type=Path)
data_export = sub.add_parser('export-supervision')
data_export.add_argument('spec', type=Path)
data_export.add_argument('--output', required=True, type=Path)
queue_check=sub.add_parser('validate-ready-queue')
queue_check.add_argument('spec',type=Path)
queue_run=sub.add_parser('run-ready-queue')
queue_run.add_argument('spec',type=Path)
queue_run.add_argument('--workspace',required=True,type=Path)
queue_memory=sub.add_parser('amend-ready-queue-memory')
queue_memory.add_argument('spec',type=Path)
queue_memory.add_argument('--workspace',required=True,type=Path)
queue_memory.add_argument('--task',action='append',required=True)
queue_memory.add_argument('--memory-mib',type=int,required=True)
queue_memory.add_argument('--reason',required=True)
submission_compile=sub.add_parser('compile-submission')
submission_compile.add_argument('spec',type=Path)
submission_compile.add_argument('--deployment',required=True,type=Path)
submission_compile.add_argument('--output',required=True,type=Path)
submission_publish=sub.add_parser('publish-submission')
submission_publish.add_argument('output',type=Path)
sub.add_parser('nodes')
sub.add_parser('asset-metadata-schema')
metadata_check=sub.add_parser('validate-asset-metadata')
metadata_check.add_argument('spec',type=Path)
args = parser.parse_args()
if args.command == 'run-cpu-batch':
    import signal
    from .cpu_batch import run_cpu_batch
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise KeyboardInterrupt('CPU preparation controller received SIGTERM')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_cpu_batch(args.spec, args.workspace, max_workers=args.max_workers,
                               item_timeout_s=args.item_timeout_s)
    finally:
        signal.signal(signal.SIGTERM, previous)
elif args.command=='summarize-job':
    from .production_report import summarize_workspace
    from .engine import write_json
    result=summarize_workspace(args.workspace,args.result)
    write_json(args.output,result)
elif args.command=='asset-metadata-schema':
    from .asset_metadata import schema_document
    result=schema_document()
elif args.command=='validate-asset-metadata':
    from .asset_metadata import validate_card
    card=validate_card(read_json(args.spec),args.spec.resolve().parent)
    result={'status':'PASS','schema':card['schema'],'asset_id':card['asset_id']}
elif args.command=='compile-submission':
    from .submission import compile_submission
    result=compile_submission(args.spec,args.deployment,args.output)
elif args.command=='publish-submission':
    from .submission import publish_submission
    result=publish_submission(args.output)
elif args.command=='amend-ready-queue-memory':
    from .ready_queue import amend_memory
    result=amend_memory(args.spec,args.workspace,args.task,args.memory_mib,args.reason)
elif args.command in ('validate-ready-queue','run-ready-queue'):
    from .ready_queue import document,run_queue
    if args.command=='validate-ready-queue':
        doc=document(args.spec);result={'status':'PASS','slots':len(doc['slots']),'tasks':len(doc['tasks'])}
    else:result=run_queue(args.spec,args.workspace)
elif args.command == 'export-supervision':
    from .data_bridge import export
    result = export(args.spec, args.output)
elif args.command in ('validate-job', 'run-job'):
    from .job import job_document, run_job
    if args.command == 'validate-job':
        doc = job_document(args.spec.resolve())
        result = {'status': 'PASS', 'items': [item['id'] for item in doc['items']], 'outputs': doc['outputs']}
    else:
        result = run_job(args.spec, args.workspace, execute_producers=args.execute_producers)
elif args.command == 'nodes':
    result = {name:{'inputs':op.input_types,'output':op.output_type} for name,op in registry().items()}
elif args.command == 'validate':
    result = {'status':'PASS','order':[n['id'] for n in validate(read_json(args.spec),registry())]}
else:
    result = execute(args.spec,args.workspace,registry())
print(json.dumps(result,ensure_ascii=False,indent=2))
if args.command == 'run-job' and result['status'] != 'COMPLETED':
    parser.exit(2 if result['status'] == 'PENDING' else 1)
if args.command == 'run-cpu-batch' and result['status'] != 'COMPLETED':
    parser.exit(1)
if args.command == 'run' and result['status'] != 'PASS':
    parser.exit(2)
if args.command=='run-ready-queue'and result['status']!='COMPLETED':parser.exit(2)
if args.command == 'export-supervision' and result['status'] == 'PARTIAL':
    parser.exit(2)
