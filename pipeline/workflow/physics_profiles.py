"""Explicit scene-instance physics, separate from asset facts and task predicates."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from .engine import Artifact,Context,NodeType,WorkflowError,member,read_json,sha256,write_json
from .asset_metadata import FILENAME,property_record,validate_card,validate_overrides


def parameters(p: dict) -> None:
    if set(p)not in ({'slot','profile'},{'slot','profile','properties'}):raise WorkflowError('Physics profile requires slot/profile and optional typed properties')
    if not isinstance(p['slot'],str)or not p['slot']:raise WorkflowError('Explicit bound slot required')
    if p['profile']not in ('benchmark_controlled','asset_prior'):raise WorkflowError('Unsupported scene physics profile')
    properties=p.get('properties',{})
    if not isinstance(properties,dict)or set(properties)-{'mass','center_of_mass','inertia','friction'}:
        raise WorkflowError('v1 scene physics supports mass, center_of_mass, inertia and friction')
    validate_overrides({'physical_properties':properties})
    if p['profile']=='benchmark_controlled'and properties:raise WorkflowError('Benchmark profile keeps the original properties')


def body_inertia(model,body: int) -> np.ndarray:
    import mujoco
    rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,model.body_iquat[body]);R=rotation.reshape(3,3)
    return R@np.diag(model.body_inertia[body])@R.T


def central_tensor(value) -> np.ndarray:
    I=np.asarray(value,dtype=float)
    if I.shape!=(3,3)or not np.isfinite(I).all()or not np.allclose(I,I.T,atol=1e-12,rtol=0):
        raise WorkflowError('Central inertia must be a finite symmetric3x3 tensor')
    eigen=np.linalg.eigvalsh(I)
    if eigen[0]<=0 or eigen[2]>eigen[0]+eigen[1]+1e-12:
        raise WorkflowError('Central inertia requires positive moments and triangle inequalities')
    return I


def transform_prior(properties: dict,binding: dict,model,body: int,normalization: dict | None=None) -> tuple[dict,dict]:
    """Mass-preserving uniform geometry scale; tensors are about the declared COM."""
    mass=properties['mass']
    if mass['status']=='unknown':raise WorkflowError('asset_prior requires a sourced positive mass')
    m=float(mass['value']);ratio=m/float(model.body_mass[body]);s=float(binding['fit_scale'])
    R=np.asarray(binding['R_body_asset']);t=np.asarray(binding['translation_body_m'])
    if s<=0 or not np.allclose(R.T@R,np.eye(3),atol=1e-8,rtol=0)or np.linalg.det(R)<0:
        raise WorkflowError('Bound scale/rotation is invalid')
    values={'mass':m,'center_of_mass':model.body_ipos[body].copy(),'inertia':body_inertia(model,body)*ratio}
    sources={'mass':copy.deepcopy(mass)}
    for name in ('center_of_mass','inertia'):
        field=properties[name]
        if field['status']=='unknown':continue
        value=np.asarray(field['value'])
        if field['frame']=='glTF scene, +Y up':
            if not normalization or 'T_asset_source'not in normalization or 'scale'not in normalization:
                raise WorkflowError('Spatial physics priors require normalized asset coordinates or recorded glTF normalization')
            N=np.asarray(normalization['T_asset_source']);a=float(normalization['scale']);Q=N[:3,:3]
            if a<=0 or N.shape!=(4,4)or not np.allclose(Q.T@Q,np.eye(3),atol=1e-10,rtol=0)or np.linalg.det(Q)<0:
                raise WorkflowError('Recorded glTF normalization must be a positive scale and proper rigid transform')
            value=Q@(a*value)+N[:3,3]if name=='center_of_mass'else a*a*(Q@central_tensor(value)@Q.T)
        elif field['frame']!='asset local, +Z up':raise WorkflowError('Spatial physics priors require normalized asset coordinates')
        if name=='center_of_mass':values[name]=s*(R@value)+t
        else:values[name]=(s*s)*(R@central_tensor(value)@R.T)
        sources[name]=copy.deepcopy(field)
    central_tensor(values['inertia'])
    if properties['friction']['status']!='unknown':
        values['friction']=np.asarray(properties['friction']['value']);sources['friction']=copy.deepcopy(properties['friction'])
    return values,sources


def _numbers(value):return ' '.join(format(float(x),'.17g')for x in value)


def configure(p: dict,inputs: dict[str,Artifact],context: Context) -> Artifact:
    import mujoco
    from .nodes import _bundle
    parameters(p);source=inputs['bundle'];document=copy.deepcopy(_bundle(source,context.use))
    if mujoco.__version__!=document['source_runtime']['mujoco']:raise WorkflowError('Physics profile runtime differs from source')
    bindings=[b for b in document.get('asset_bindings',[])if b['slot']==p['slot']]
    if len(bindings)!=1:raise WorkflowError('Physics profile requires one bound rigid target')
    binding=bindings[0];metadata_path=binding.get('asset_metadata',FILENAME)
    card=validate_card(read_json(member(source.root,metadata_path)),source.root)
    binding_index=document['asset_bindings'].index(binding)
    receipt_path='physics-profile'+(f'-{binding_index:03d}'if binding_index else'')+'.json'
    model=mujoco.MjModel.from_xml_path(str(member(source.root,document['mjcf'])))
    instances=[row for row in card['scene_instances']if row['slot']==p['slot'] and row['body']==binding['body']]
    if len(instances)!=1:raise WorkflowError('Physics metadata must belong to the selected bound slot and body')
    instance=instances[0]
    if instance['physics_profile']!='benchmark_controlled':raise WorkflowError('Configure from the original benchmark-controlled scene, not an applied prior')
    body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,binding['body'])
    if body<1 or np.any(model.body_parentid[body+1:]==body):raise WorkflowError('Physics profile requires one rigid leaf body')
    for name in document['files']:
        target=member(context.output,name);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(member(source.root,name),target)
    contacts=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,n)for n in binding['contact_geoms']]
    if not contacts or min(contacts)<0:raise WorkflowError('Bound collision geoms are absent')
    inputs_used={};values=None
    if p['profile']=='asset_prior':
        properties=copy.deepcopy(card['physical_properties']);properties.update(copy.deepcopy(p.get('properties',{})))
        values,inputs_used=transform_prior(properties,binding,model,body,card['geometry']['normalization'])
        tree=ET.parse(member(context.output,document['mjcf']));element=tree.getroot().find(f'.//body[@name="{binding["body"]}"]')
        if element is None:raise WorkflowError('Target body XML is absent')
        inertial=element.find('inertial')
        if inertial is None:inertial=ET.Element('inertial');element.insert(0,inertial)
        inertial.attrib.clear();I=values['inertia']
        moments, axes = np.linalg.eigh(central_tensor(I))
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        principal_wxyz = np.empty(4)
        mujoco.mju_mat2Quat(principal_wxyz, np.ascontiguousarray(axes).reshape(9))
        # Precompute the principal frame so compiler fullinertia tolerances do
        # not discard small, valid cross terms before the strict readback.
        inertial.attrib.update(mass=format(values['mass'],'.17g'),pos=_numbers(values['center_of_mass']),
            diaginertia=_numbers(moments),quat=_numbers(principal_wxyz))
        if 'friction'in values:
            for name in binding['contact_geoms']:
                geom=element.find(f'geom[@name="{name}"]')
                if geom is None:raise WorkflowError('Target contact geom XML is absent')
                geom.set('friction',_numbers(values['friction']))
        tree.write(member(context.output,document['mjcf']),encoding='utf-8')
    fitted=mujoco.MjModel.from_xml_path(str(member(context.output,document['mjcf'])))
    if (model.nq,model.nv,model.nu)!=(fitted.nq,fitted.nv,fitted.nu):raise WorkflowError('Physics profile changed state/action dimensions')
    # Non-target bodies, cameras, visual/collision shape and controller contracts stay fixed.
    others=np.arange(model.nbody)!=body
    for field in ('body_mass','body_ipos','body_inertia','body_iquat'):
        np.testing.assert_array_equal(getattr(model,field)[others],getattr(fitted,field)[others])
    for field in ('body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_type','geom_dataid',
            'cam_pos','cam_quat','cam_fovy','jnt_type','jnt_qposadr','jnt_dofadr','actuator_ctrlrange','actuator_gainprm','actuator_biasprm'):
        np.testing.assert_array_equal(getattr(model,field),getattr(fitted,field))
    if values is not None:
        np.testing.assert_allclose(fitted.body_mass[body],values['mass'],rtol=1e-12,atol=0)
        np.testing.assert_allclose(fitted.body_ipos[body],values['center_of_mass'],rtol=0,atol=1e-12)
        tensor_error=float(np.linalg.norm(body_inertia(fitted,body)-values['inertia'])/np.linalg.norm(values['inertia']))
        if tensor_error>1e-7:raise WorkflowError('Compiled principal-axis inertia differs from requested central tensor')
        if 'friction'in values:np.testing.assert_allclose(fitted.geom_friction[contacts],np.tile(values['friction'],(len(contacts),1)),rtol=0,atol=0)
        data=mujoco.MjData(fitted);flag=mujoco.mjtState.mjSTATE_INTEGRATION
        state_path=member(context.output,document['initial_state'])
        with np.load(state_path,allow_pickle=False)as z:
            state_arrays={key:z[key] for key in z.files}
            mujoco.mj_setState(fitted,data,state_arrays['integration'],flag)
        data.qacc_warmstart[:]=0;mujoco.mj_forward(fitted,data);state=np.empty(mujoco.mj_stateSize(fitted,flag))
        mujoco.mj_getState(fitted,data,state,flag)
        state_arrays.update(integration=state,qacc=data.qacc,qpos=data.qpos);np.savez(state_path,**state_arrays)
    evidence=[receipt_path]
    def inherited(value,unit,frame=None):
        return property_record(value,unit=unit,frame=frame,source_kind='benchmark_inherited',status='controlled_assumption',evidence=evidence)
    effective=instance['effective_physics']
    effective['mass']=copy.deepcopy(inputs_used.get('mass',inherited(float(fitted.body_mass[body]),'kg')))
    if 'center_of_mass'in inputs_used:
        effective['center_of_mass']=property_record(fitted.body_ipos[body].tolist(),unit='m',frame='body local',
            source_kind='geometry_derived',status='derived',evidence=evidence)
    else:effective['center_of_mass']=inherited(fitted.body_ipos[body].tolist(),'m','body local')
    effective['principal_axes_wxyz']=fitted.body_iquat[body].tolist()
    if p['profile']=='asset_prior':
        field=property_record(fitted.body_inertia[body].tolist(),unit='kg*m^2',frame='body inertial principal axes',
            source_kind='geometry_derived'if'inertia'in inputs_used else'class_prior',
            status='derived'if'inertia'in inputs_used else'assumed',evidence=evidence)
        field['assumptions']=['Mass-preserving uniform scale: I_body=s^2 R I_asset R^T about COM'if'inertia'in inputs_used
            else'Original benchmark central inertia scaled by mass ratio; retained radius-of-gyration distribution prior']
        effective['principal_inertia']=field
    else:effective['principal_inertia']=inherited(fitted.body_inertia[body].tolist(),'kg*m^2','body inertial principal axes')
    friction=np.unique(fitted.geom_friction[contacts],axis=0)
    if len(friction)!=1:raise WorkflowError('v1 profile uses a shared target geom friction tuple')
    effective['friction']=copy.deepcopy(inputs_used.get('friction',inherited(friction[0].tolist(),'MuJoCo friction tuple')))
    instance['physics_profile']=p['profile'];instance['physics_configuration']=receipt_path
    validate_card(card,context.output);write_json(member(context.output,metadata_path),card)
    record={'schema':'gen2sim_scene_physics_profile_v1','status':'PASS','profile':p['profile'],'slot':p['slot'],
        'body':binding['body'],'source_bundle_sha256':sha256(source.root/'bundle.json'),
        'source_asset_metadata_sha256':sha256(member(source.root,metadata_path)),'input_properties':inputs_used,
        'asset_facts_unchanged':card['physical_properties']==read_json(member(source.root,metadata_path))['physical_properties'],
        'geometry_scale':binding['fit_scale'],'mass_policy':'preserve declared mass at the existing geometry scale',
        'asset_normalization':card['geometry']['normalization'],
        'central_inertia_body_kg_m2':body_inertia(fitted,body).tolist(),'effective_physics':effective,
        'requested_central_inertia_body_kg_m2':values['inertia'].tolist()if values is not None else None,
        'inertia_tensor_relative_error':tensor_error if values is not None else 0.,
        'geometry_Gaussian_controller_camera_contracts_preserved':True,
        'friction_scope':'Per-geom tuple; contact-pair mixing uses original model rules',
        'original_task_semantics_preserved':True,'runtime':{'mujoco':mujoco.__version__}}
    write_json(context.output/receipt_path,record)
    binding['physics_configuration']=receipt_path
    document['physics_configuration']=receipt_path
    document.setdefault('physics_configurations',{})[p['slot']]=receipt_path
    if p['profile']=='asset_prior':
        binding['geometry_binding_preserved_compiled_arrays']=binding.pop('preserved_compiled_arrays',{})
        binding['physical_properties']=f'Scene-instance sourced prior applied; see {receipt_path} and {metadata_path}#/scene_instances'
    document['files']={n:{'bytes':member(context.output,n).stat().st_size,'sha256':sha256(member(context.output,n))}
        for n in set(document['files'])|{receipt_path,metadata_path}}
    write_json(context.output/'bundle.json',document)
    return Artifact('SceneBundle',context.output,source.allowed_uses)


def registry() -> dict[str,NodeType]:
    return {'configure_scene_physics':NodeType({'bundle':'SceneBundle'},'SceneBundle',configure,parameters)}
