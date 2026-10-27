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
sub.add_parser('nodes')
args = parser.parse_args()
if args.command == 'nodes':
    result = {name:{'inputs':op.input_types,'output':op.output_type} for name,op in registry().items()}
elif args.command == 'validate':
    result = {'status':'PASS','order':[n['id'] for n in validate(read_json(args.spec),registry())]}
else:
    result = execute(args.spec,args.workspace,registry())
print(json.dumps(result,ensure_ascii=False,indent=2))
