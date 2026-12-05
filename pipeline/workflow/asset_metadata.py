"""Versioned asset facts and separately observed benchmark-instance parameters."""
from __future__ import annotations

import copy
import functools
import json
from pathlib import Path

from .engine import WorkflowError, member, read_json, sha256, write_json

SCHEMA_NAME = 'gen2sim_asset_metadata_v1'
FILENAME = 'asset.metadata.json'
SOURCES = ['measured','manufacturer_declared','user_declared','task_declared',
           'geometry_derived','model_estimate','class_prior','benchmark_inherited','unknown']
STATUSES = ['measured','declared','derived','estimated','assumed','intended','controlled_assumption','unknown']


def _quantity(value, unit, frames=None):
    return {'allOf':[{'$ref':'#/$defs/property'}, {'properties':{
        'value':{'anyOf':[{'type':'null'},value]}, 'unit':{'const':unit},
        **({'frame':{'enum':frames}} if frames is not None else {})}}]}


_VECTOR = {'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'}}
_MATRIX = {'type':'array','minItems':3,'maxItems':3,'items':_VECTOR}
_TEXT = {'type':'string','minLength':1}


def _spatial_quantity(value,unit):
    result=_quantity(value,unit,[None,'asset local, +Z up','glTF scene, +Y up'])
    result['allOf'].append({'if':{'properties':{'status':{'not':{'const':'unknown'}}}},
        'then':{'properties':{'frame':{'type':'string'}}}})
    return result


_SEMANTICS = {'type':'object','additionalProperties':False,'properties':{
    'name':_quantity(_TEXT,None,[None]), 'category':_quantity(_TEXT,None,[None]),
    'qcode':_quantity({'type':'string','pattern':'^Q[0-9]+$'},None,[None]),
    'application_contexts':_quantity({'type':'array','items':_TEXT,'minItems':1,'uniqueItems':True},None,[None])}}
_PHYSICS = {'type':'object','additionalProperties':False,'properties':{
    'mass':_quantity({'type':'number','exclusiveMinimum':0},'kg',[None]),
    'density':_quantity({'type':'number','exclusiveMinimum':0},'kg/m^3',[None]),
    'center_of_mass':_spatial_quantity(_VECTOR,'m'),
    'inertia':_spatial_quantity(_MATRIX,'kg*m^2'),
    'contact_material':_quantity(_TEXT,None,[None]),
    'friction':_quantity({'type':'array','items':{'type':'number','minimum':0},'minItems':3,'maxItems':3},'MuJoCo friction tuple',[None]),
    'restitution':_quantity({'type':'number','minimum':0,'maximum':1},'1',[None])}}


def schema_document():
    """Return a standalone Draft2020-12 schema; this Python module owns its version."""
    prop={'type':'object','additionalProperties':False,
          'required':['value','unit','frame','source_kind','status','evidence','assumptions','uncertainty'],
          'properties':{'value':{},'unit':{'type':['string','null']},'frame':{'type':['string','null']},
              'source_kind':{'enum':SOURCES},'status':{'enum':STATUSES},
              'evidence':{'type':'array','items':_TEXT},'assumptions':{'type':'array','items':_TEXT},
              'uncertainty':{'type':'object'}},
          'allOf':[
              {'if':{'properties':{'status':{'const':'unknown'}}},
               'then':{'properties':{'value':{'type':'null'},'source_kind':{'const':'unknown'}}}},
              {'if':{'properties':{'source_kind':{'const':'unknown'}}},
               'then':{'properties':{'value':{'type':'null'},'status':{'const':'unknown'}}}},
              {'if':{'properties':{'status':{'not':{'const':'unknown'}}}},
               'then':{'properties':{'value':{'not':{'type':'null'}},'evidence':{'minItems':1}}}},
              {'if':{'properties':{'status':{'const':'measured'}}},
               'then':{'properties':{'source_kind':{'const':'measured'}}}},
              {'if':{'properties':{'source_kind':{'const':'benchmark_inherited'}}},
               'then':{'properties':{'status':{'const':'controlled_assumption'}}}}]}
    semantics=copy.deepcopy(_SEMANTICS);semantics['required']=list(semantics['properties'])
    physics=copy.deepcopy(_PHYSICS);physics['required']=list(physics['properties'])
    return {'$schema':'https://json-schema.org/draft/2020-12/schema',
        'title':SCHEMA_NAME,'type':'object','additionalProperties':False,
        'required':['schema','asset_id','source','geometry','semantics','appearance','physical_properties',
                    'representations','scene_instances','external_conformance'],
        'properties':{'schema':{'const':SCHEMA_NAME},'asset_id':{'type':'string','pattern':'^sha256:[0-9a-f]{64}$'},
            'source':{'type':'object'},'geometry':{'type':'object','required':['units','frame','bounds','normalization'],
                'properties':{'units':{'const':'m'},'frame':{'enum':['asset local, +Z up','reference model world, +Z up']},
                    'bounds':{'type':'array','items':_VECTOR,'minItems':2,'maxItems':2},'normalization':{'type':'object'}}},
            'semantics':semantics,'appearance':{'type':'object'},'physical_properties':physics,
            'representations':{'type':'array','items':{'type':'object','additionalProperties':False,
                'required':['kind','path','sha256','frame'],'properties':{'kind':_TEXT,'path':_TEXT,
                    'sha256':{'type':'string','pattern':'^[0-9a-f]{64}$'},'frame':_TEXT}}},
            'scene_instances':{'type':'array','items':{'type':'object','required':['physics_profile','slot','body','transform','effective_physics'],
                'properties':{'physics_profile':{'enum':['benchmark_controlled','asset_prior']},'slot':_TEXT,'body':_TEXT,
                    'transform':{'type':'object'},'effective_physics':{'type':'object','required':['mass','center_of_mass','principal_inertia','principal_axes_wxyz','friction'],
                        'properties':{'mass':_PHYSICS['properties']['mass'],'center_of_mass':_quantity(_VECTOR,'m',['body local']),
                            'principal_inertia':_quantity({'type':'array','minItems':3,'maxItems':3,'items':{'type':'number','exclusiveMinimum':0}},'kg*m^2',['body inertial principal axes']),
                            'principal_axes_wxyz':{'type':'array','minItems':4,'maxItems':4,'items':{'type':'number'}},
                            'friction':_PHYSICS['properties']['friction']}}}}},
            'external_conformance':{'const':{'status':'reference_only','validator_run':False}}},
        '$defs':{'property':prop}}


@functools.lru_cache(maxsize=1)
def _validator():
    from jsonschema import Draft202012Validator
    schema=schema_document();Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_card(card, root=None):
    try:
        json.dumps(card,allow_nan=False)
    except (TypeError,ValueError) as exc:
        raise WorkflowError('Asset metadata requires finite JSON values') from exc
    error=next(_validator().iter_errors(card),None)
    if error is not None:
        raise WorkflowError('Invalid asset metadata at '+'.'.join(map(str,error.absolute_path))+': '+error.message)
    if root is not None:
        for row in card['representations']:
            path=member(Path(root),row['path'])
            if not path.is_file() or sha256(path)!=row['sha256']:
                raise WorkflowError('Asset metadata representation differs: '+row['path'])
    return card


def validate_overrides(value):
    """Input hints use the same typed property records, with no inferred measurements."""
    from jsonschema import Draft202012Validator
    if not isinstance(value,dict) or set(value)-{'semantics','physical_properties'}:
        raise WorkflowError('asset_metadata accepts semantics and physical_properties')
    template=schema_document()
    schema={'type':'object','properties':{'semantics':_SEMANTICS,'physical_properties':_PHYSICS},
            '$defs':template['$defs']}
    try:json.dumps(value,allow_nan=False)
    except (TypeError,ValueError) as exc:raise WorkflowError('asset_metadata requires finite JSON values')from exc
    error=next(Draft202012Validator(schema).iter_errors(value),None)
    if error is not None:raise WorkflowError('Invalid asset_metadata input: '+error.message)


def property_record(value=None, *, unit=None, frame=None, source_kind='unknown', status='unknown', evidence=()):
    return {'value':value,'unit':unit,'frame':frame,'source_kind':source_kind,'status':status,
            'evidence':list(evidence),'assumptions':[],
            'uncertainty':{'state':'unknown'if status=='unknown'else'not_quantified'}}


def _representations(root,record,bound=False,geometry_directory='bound-asset',include_gaussian=True):
    root=Path(root);rows=[]
    for name,kind in [('visual.obj','visual_mesh'),('visual.msh','visual_mesh'),
                      ('base-color.png','base_color_texture'),('source-visual/base-color.png','base_color_texture'),
                      ('collision/manifest.json','collision_manifest'),('raw.glb','original_glb')]:
        path=root/name
        if path.is_file():rows.append({'kind':kind,'path':name,'sha256':sha256(path),
            'frame':'glTF scene, +Y up'if kind=='original_glb'else'asset local, +Z up'})
    if bound:
        rows=[]
        for path in sorted((root/geometry_directory).glob('*')):
            if path.suffix in ('.obj','.msh','.png'):
                rows.append({'kind':'bound_visual_mesh'if path.stem=='visual'else'bound_asset_member',
                    'path':path.relative_to(root).as_posix(),'sha256':sha256(path),'frame':'body local'})
        path=root/'appearance/gaussians.npz'
        if include_gaussian and path.is_file():rows.append({'kind':'bound_gaussian','path':'appearance/gaussians.npz',
            'sha256':sha256(path),'frame':'body local'})
    return rows


def write_import_card(record,root,*,filename=FILENAME):
    source=record['source'];identity=source.get('identity') or source['files'][source['mesh']]
    hints=source.get('asset_metadata',{});validate_overrides(hints)
    semantics={key:property_record()for key in _SEMANTICS['properties']}
    for key in semantics:semantics[key]['unit']=None
    physical={key:property_record(unit=spec['allOf'][1]['properties']['unit']['const'],
        frame='asset local, +Z up'if key in('center_of_mass','inertia')else None)
        for key,spec in _PHYSICS['properties'].items()}
    semantics.update(copy.deepcopy(hints.get('semantics',{})));physical.update(copy.deepcopy(hints.get('physical_properties',{})))
    card={'schema':SCHEMA_NAME,'asset_id':'sha256:'+identity['sha256'],
        'source':copy.deepcopy(source),'geometry':{'units':'m','frame':'asset local, +Z up','bounds':record['bounds'],
            'normalization':record.get('transform',{'scale':record.get('scale'),'T_asset_source':record.get('T_asset_source')})},
        'semantics':semantics,'appearance':{key:record[key]for key in ('rgba','base_color','source_visual')if key in record},
        'physical_properties':physical,'representations':_representations(root,record),'scene_instances':[],
        'external_conformance':{'status':'reference_only','validator_run':False}}
    validate_card(card,root);write_json(Path(root)/filename,card)
    record['asset_metadata']=filename
    return card


def read_card(root):
    root=Path(root)
    return validate_card(read_json(root/FILENAME),root)


def carry_card(source_root,destination,record,*,filename=FILENAME):
    """Legacy artifacts stay admissible; their source record supplies an unknown card."""
    source_root,destination=Path(source_root),Path(destination)
    if (source_root/FILENAME).is_file():card=copy.deepcopy(read_card(source_root))
    else:card=write_import_card(record,destination,filename=filename)
    card['representations']=_representations(destination,record)
    validate_card(card,destination);write_json(destination/filename,card);record['asset_metadata']=filename
    return card


def write_bound_card(asset_root,destination,record,binding,model,body_id,*,
                     metadata_path=FILENAME,binding_index=0,geometry_directory='bound-asset'):
    """Observe the selected runtime values; never apply asset estimates to physics."""
    import numpy as np
    import mujoco
    card=carry_card(asset_root,destination,record,filename=metadata_path)
    evidence=[f'bundle.json#/asset_bindings/{binding_index}/physical_properties']
    def inherited(value,unit,frame=None):
        return property_record(value,unit=unit,frame=frame,source_kind='benchmark_inherited',
                               status='controlled_assumption',evidence=evidence)
    contacts=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)for name in binding['contact_geoms']]
    # Binding writes all contact parts with the original slot's shared friction.
    friction=np.unique(model.geom_friction[contacts],axis=0)
    if len(friction)!=1:raise WorkflowError('Bound metadata requires the shared slot contact-friction convention')
    card['scene_instances']=[{'physics_profile':'benchmark_controlled','slot':binding['slot'],'body':binding['body'],
        'runtime':{'engine':'mujoco','version':mujoco.__version__,'friction_order':['sliding','torsional','rolling']},
        'transform':{k:binding[k]for k in ('fit_scale','R_body_asset','translation_body_m')},
        'effective_physics':{'mass':inherited(float(model.body_mass[body_id]),'kg'),
            'center_of_mass':inherited(model.body_ipos[body_id].tolist(),'m','body local'),
            'principal_inertia':inherited(model.body_inertia[body_id].tolist(),'kg*m^2','body inertial principal axes'),
            'principal_axes_wxyz':model.body_iquat[body_id].tolist(),
            'friction':inherited(friction[0].tolist(),'MuJoCo friction tuple')}}]
    card['representations']=_representations(destination,record,bound=True,
        geometry_directory=geometry_directory,include_gaussian=False)
    validate_card(card,destination);write_json(Path(destination)/metadata_path,card)
    binding['asset_metadata']=metadata_path
    return card


def refresh_bound_gaussian(root,document):
    root=Path(root)
    appearance=document.get('gaussian_appearance',{})
    binding=next((b for b in document.get('asset_bindings',[]) if b['slot']==appearance.get('slot')), {})
    filename=binding.get('asset_metadata',FILENAME)
    if not(root/filename).exists():return
    card=validate_card(read_json(member(root,filename)),root)
    card['representations']=_representations(root,{},bound=True,
        geometry_directory=binding.get('geometry_directory','bound-asset'))
    validate_card(card,root);write_json(member(root,filename),card)
