import copy
from pathlib import Path
import mujoco
import numpy as np
import pytest

from .asset_metadata import property_record,read_card,write_import_card,write_bound_card
from .engine import Artifact,Context,WorkflowError,read_json,sha256,write_json
from .physics_profiles import configure,transform_prior,central_tensor,body_inertia


def prior(value,unit=None,frame=None):
    return property_record(value,unit=unit,frame=frame,source_kind='class_prior',status='assumed',evidence=['Explicit interface fixture, not a real-object measurement'])


@pytest.fixture
def source(tmp_path):
    root=tmp_path/'scene';root.mkdir()
    xml='''<mujoco><worldbody><camera name="camera" pos="0 -1 1"/><body name="target"><freejoint/>
    <inertial mass=".5" pos=".001 .002 .003" diaginertia=".001 .002 .0025"/>
    <geom name="visual" type="box" size=".05 .04 .06" group="1" contype="0" conaffinity="0"/>
    <geom name="contact" type="box" size=".05 .04 .06" friction=".9 .02 .01"/></body></worldbody></mujoco>'''
    (root/'scene.xml').write_text(xml);(root/'task.bddl').write_text('fixed semantic fixture')
    model=mujoco.MjModel.from_xml_path(str(root/'scene.xml'));data=mujoco.MjData(model);flag=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(model,flag));mujoco.mj_getState(model,data,state,flag)
    np.savez(root/'state.npz',integration=state,qacc=data.qacc);np.save(root/'bank.npy',np.zeros(3))
    record={'source':{'identity':{'sha256':'a'*64}},'bounds':[[-.05,-.04,-.06],[.05,.04,.06]]}
    write_import_card(record,root)
    binding={'slot':'target','body':'target','contact_geoms':['contact'],'visual_geoms':['visual'],'fit_scale':.8,
        'R_body_asset':[[0,-1,0],[1,0,0],[0,0,1]],'translation_body_m':[.01,-.02,.03],'preserved_compiled_arrays':{'body_mass':0}}
    write_bound_card(root,root,record,binding,model,1)
    d={'schema':'gen2sim_scene_bundle_v1','allowed_uses':['physics_diagnostic'],'units':'m','frame':'MuJoCo world, +Z up',
        'mjcf':'scene.xml','bddl':'task.bddl','initial_state':'state.npz','initial_bank_state':'bank.npy',
        'source_runtime':{'mujoco':mujoco.__version__},'asset_bindings':[binding],
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}for p in root.iterdir()}}
    write_json(root/'bundle.json',d);return Artifact('SceneBundle',root,('physics_diagnostic',))


def run(source,tmp_path,p):
    out=tmp_path/'output';out.mkdir()
    return configure(p,{'bundle':source},Context(tmp_path,out,'physics_diagnostic'))


def test_default_keeps_XML_physics_and_unknown_asset_facts(source,tmp_path):
    out=run(source,tmp_path,{'slot':'target','profile':'benchmark_controlled'})
    assert sha256(source.root/'scene.xml')==sha256(out.root/'scene.xml')
    card=read_card(out.root);assert card['physical_properties']['mass']['status']=='unknown'
    assert card['scene_instances'][0]['effective_physics']['mass']['source_kind']=='benchmark_inherited'


def test_mass_prior_changes_instance_with_explicit_inertia_assumption(source,tmp_path):
    out=run(source,tmp_path,{'slot':'target','profile':'asset_prior','properties':{'mass':prior(.2,'kg')}})
    old=mujoco.MjModel.from_xml_path(str(source.root/'scene.xml'));new=mujoco.MjModel.from_xml_path(str(out.root/'scene.xml'))
    assert new.body_mass[1]==pytest.approx(.2)
    np.testing.assert_allclose(body_inertia(new,1),body_inertia(old,1)*.4,rtol=1e-12,atol=1e-15)
    card=read_card(out.root);instance=card['scene_instances'][0]
    assert card['physical_properties']['mass']['status']=='unknown'
    assert instance['physics_profile']=='asset_prior'and instance['effective_physics']['principal_inertia']['source_kind']=='class_prior'
    assert sha256(source.root/'task.bddl')==sha256(out.root/'task.bddl')
    with pytest.raises(WorkflowError,match='original benchmark-controlled'):
        second=tmp_path/'second';second.mkdir();configure({'slot':'target','profile':'benchmark_controlled'},{'bundle':out},Context(tmp_path,second,'physics_diagnostic'))


def test_declared_tensor_transform_matches_transformed_point_masses(source,tmp_path):
    model=mujoco.MjModel.from_xml_path(str(source.root/'scene.xml'))
    binding=read_json(source.root/'bundle.json')['asset_bindings'][0]
    angle=.3;Rx=np.array([[1,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    R=np.asarray(binding['R_body_asset'])@Rx;binding['R_body_asset']=R.tolist()
    points=np.array([[-.02,-.03,-.01],[.04,-.03,-.01],[-.02,.05,-.01],[.04,.05,-.01],[-.02,-.03,.07],[.04,-.03,.07],[-.02,.05,.07],[.04,.05,.07]])
    mass=.2;com=points.mean(axis=0);offsets=points-com
    I=sum((mass/len(points))*(v@v*np.eye(3)-np.outer(v,v))for v in offsets)
    properties=copy.deepcopy(read_card(source.root)['physical_properties'])
    properties.update(mass=prior(mass,'kg'),center_of_mass=prior(com.tolist(),'m','asset local, +Z up'),inertia=prior(I.tolist(),'kg*m^2','asset local, +Z up'))
    result,_=transform_prior(properties,binding,model,1)
    transformed=.8*points@R.T+binding['translation_body_m'];center=transformed.mean(axis=0);offsets=transformed-center
    oracle=sum((mass/len(points))*(v@v*np.eye(3)-np.outer(v,v))for v in offsets)
    np.testing.assert_allclose(result['center_of_mass'],center,atol=1e-15)
    np.testing.assert_allclose(result['inertia'],oracle,atol=1e-15)


def test_COM_tensor_and_friction_are_applied_in_real_compiled_model(source,tmp_path):
    props={'mass':prior(.2,'kg'),'center_of_mass':prior([.01,.02,.03],'m','asset local, +Z up'),
        'inertia':prior([[.001,0,0],[0,.002,0],[0,0,.0025]],'kg*m^2','asset local, +Z up'),
        'friction':prior([.4,.01,.002],'MuJoCo friction tuple')}
    out=run(source,tmp_path,{'slot':'target','profile':'asset_prior','properties':props})
    model=mujoco.MjModel.from_xml_path(str(out.root/'scene.xml'))
    np.testing.assert_allclose(model.body_ipos[1],[-.006,-.012,.054],atol=1e-12)
    np.testing.assert_allclose(body_inertia(model,1),np.diag([.002,.001,.0025])*.8**2,atol=1e-12)
    np.testing.assert_allclose(model.geom_friction[1],[.4,.01,.002],rtol=0,atol=0)


def test_small_physical_cross_terms_survive_real_compilation(source,tmp_path):
    """A nearly principal tensor still carries valid nonzero cross terms.

    Compare the compiled body tensor with its rotated/scaled physical oracle;
    compiler diagonalisation must preserve those terms within the existing contract.
    """
    tensor=np.diag([1e-4,1.5e-4,2e-4]);tensor[0,1]=tensor[1,0]=3e-11
    out=run(source,tmp_path,{'slot':'target','profile':'asset_prior','properties':{
        'mass':prior(.2,'kg'),'inertia':prior(tensor.tolist(),'kg*m^2','asset local, +Z up')}})
    model=mujoco.MjModel.from_xml_path(str(out.root/'scene.xml'))
    rotation=np.asarray(read_json(source.root/'bundle.json')['asset_bindings'][0]['R_body_asset'])
    expected=.8**2*rotation@tensor@rotation.T
    np.testing.assert_allclose(body_inertia(model,1),expected,rtol=1e-9,atol=1e-18)
    assert read_json(out.root/'physics-profile.json')['inertia_tensor_relative_error']<1e-10


def test_glTF_properties_follow_existing_import_scale_and_rigid_transform(source):
    model=mujoco.MjModel.from_xml_path(str(source.root/'scene.xml'));binding=read_json(source.root/'bundle.json')['asset_bindings'][0]
    props=copy.deepcopy(read_card(source.root)['physical_properties']);props.update(mass=prior(.2,'kg'),
        center_of_mass=prior([.01,.02,.03],'m','glTF scene, +Y up'),
        inertia=prior(np.diag([.001,.002,.0025]).tolist(),'kg*m^2','glTF scene, +Y up'))
    N=np.eye(4);N[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]];N[:3,3]=[.01,0,0]
    result,_=transform_prior(props,binding,model,1,{'scale':2,'T_asset_source':N.tolist()})
    R=np.asarray(binding['R_body_asset']);canonical=N[:3,:3]@(2*np.array([.01,.02,.03]))+N[:3,3]
    np.testing.assert_allclose(result['center_of_mass'],.8*R@canonical+binding['translation_body_m'])
    np.testing.assert_allclose(result['inertia'],.8**2*4*R@N[:3,:3]@np.diag([.001,.002,.0025])@N[:3,:3].T@R.T,atol=1e-15)


def test_unknown_mass_and_unsupported_spatial_frame_are_explicit(source,tmp_path):
    with pytest.raises(WorkflowError,match='sourced positive mass'):run(source,tmp_path,{'slot':'target','profile':'asset_prior'})
    properties=copy.deepcopy(read_card(source.root)['physical_properties']);properties['mass']=prior(.2,'kg')
    properties['center_of_mass']=prior([0,0,0],'m','glTF scene, +Y up')
    model=mujoco.MjModel.from_xml_path(str(source.root/'scene.xml'))
    with pytest.raises(WorkflowError,match='normalized asset'):transform_prior(properties,read_json(source.root/'bundle.json')['asset_bindings'][0],model,1)


@pytest.mark.parametrize('value',[[[1,0,0],[0,1,0],[0,0,3]],[[1,1,0],[0,1,0],[0,0,1]]])
def test_invalid_central_inertia_is_rejected(value):
    with pytest.raises(WorkflowError,match='inertia'):central_tensor(value)


def test_composed_slots_use_their_own_cards_and_keep_both_receipts(source,tmp_path):
    import xml.etree.ElementTree as ET
    from .asset_metadata import validate_card
    root=source.root;tree=ET.parse(root/'scene.xml');world=tree.getroot().find('worldbody')
    other=copy.deepcopy(world.find('body'));other.set('name','other');other.set('pos','.3 0 0')
    other.find('geom[@name="visual"]').set('name','other_visual')
    other.find('geom[@name="contact"]').set('name','other_contact');world.append(other)
    tree.write(root/'scene.xml')
    model=mujoco.MjModel.from_xml_path(str(root/'scene.xml'));data=mujoco.MjData(model)
    flag=mujoco.mjtState.mjSTATE_INTEGRATION;state=np.empty(mujoco.mj_stateSize(model,flag))
    mujoco.mj_getState(model,data,state,flag);np.savez(root/'state.npz',integration=state,source_marker=[19])
    document=read_json(root/'bundle.json');binding=copy.deepcopy(document['asset_bindings'][0])
    binding.update(slot='other',body='other',contact_geoms=['other_contact'],visual_geoms=['other_visual'],
                   asset_metadata='asset.metadata-001.json',geometry_directory='bound-asset-001')
    document['asset_bindings'].append(binding)
    second_card=copy.deepcopy(read_card(root));second_card['scene_instances'][0].update(slot='other',body='other')
    second_card['physical_properties']['mass']=prior(.3,'kg')
    validate_card(second_card,root);write_json(root/'asset.metadata-001.json',second_card)
    document['files']={p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}for p in root.iterdir()if p.name!='bundle.json'}
    write_json(root/'bundle.json',document)
    original_first_card=(root/'asset.metadata.json').read_bytes()
    second=run(source,tmp_path,{'slot':'other','profile':'asset_prior'})
    assert (second.root/'asset.metadata.json').read_bytes()==original_first_card
    model=mujoco.MjModel.from_xml_path(str(second.root/'scene.xml'))
    np.testing.assert_allclose(model.body_mass[1:],[.5,.3])
    second_instance=read_json(second.root/'asset.metadata-001.json')['scene_instances'][0]
    assert second_instance['physics_configuration']=='physics-profile-001.json'
    assert second_instance['effective_physics']['principal_inertia']['evidence']==['physics-profile-001.json']
    receipt=read_json(second.root/'physics-profile-001.json')
    assert receipt['slot']=='other'
    assert receipt['source_asset_metadata_sha256']==sha256(root/'asset.metadata-001.json')
    assert receipt['asset_facts_unchanged']
    destination=tmp_path/'both';destination.mkdir()
    both=configure({'slot':'target','profile':'asset_prior','properties':{'mass':prior(.2,'kg')}},
        {'bundle':second},Context(tmp_path,destination,'physics_diagnostic'))
    assert sha256(both.root/'physics-profile-001.json')==sha256(second.root/'physics-profile-001.json')
    assert sha256(both.root/'asset.metadata-001.json')==sha256(second.root/'asset.metadata-001.json')
    result=read_json(both.root/'bundle.json')
    assert result['physics_configurations']=={'other':'physics-profile-001.json','target':'physics-profile.json'}
    assert result['asset_bindings'][0]['physics_configuration']=='physics-profile.json'
    assert result['asset_bindings'][1]['physics_configuration']=='physics-profile-001.json'
    model=mujoco.MjModel.from_xml_path(str(both.root/'scene.xml'))
    np.testing.assert_allclose(model.body_mass[1:],[.2,.3])
    with np.load(both.root/'state.npz',allow_pickle=False)as arrays:assert arrays['source_marker'].tolist()==[19]
