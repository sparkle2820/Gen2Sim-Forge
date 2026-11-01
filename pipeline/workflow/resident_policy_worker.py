"""Read serial frozen-scene requests; result files provide the acknowledgement."""
import json
from pathlib import Path
import sys
import traceback

from .engine import read_json,write_json


def serve():
    from .consumer_worker import evaluate
    resident={}
    for line in sys.stdin:
        message=json.loads(line);receipt=Path(message['receipt'])
        try:
            request=read_json(Path(message['request']))
            if request.get('projection')or request.get('head')or any(c['arm']!='base'for c in request['cases']):
                raise ValueError('Resident mode supports frozen base-policy scene evaluation')
            evaluate(request,resident=resident)
            result=read_json(Path(request['output'])/'evaluation.json')
            write_json(receipt,{'status':'PASS','model_loads':result['model_loads'],'evaluation_status':result['status']})
        except Exception as exc:
            write_json(receipt,{'status':'FAILED','error_type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
            # Parent owns failure continuation and process teardown.
            return


if __name__=='__main__':serve()
