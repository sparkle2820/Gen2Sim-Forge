"""Metadata ownership, reference frames and actual exported Gaussian members."""
import copy
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from workflow.asset_metadata import property_record,read_card,validate_overrides
from workflow.engine import Artifact,Context,WorkflowError,read_json,sha256,write_json
from workflow.gaussian_metadata import (check_observation_properties,snapshot_mesh_properties,
                                       write_gaussian_card,fit_input_identity)
from workflow.gaussian_nodes import fit_gaussian,helpers
from workflow.generated_nodes import fit_generated_gaussian
from workflow.test_mesh_nodes import mesh_source,imported


def source_observations(root,*,generated=False,mesh=True):
    root.mkdir();train=[];held=[]
    for i in range(3):
        rgba=np.zeros((256,256,4),dtype=np.uint8);rgba[80:176,80:176]=[200,100,50,255]
        Image.fromarray(rgba).save(root/f'{i}-rgba.png')
        Image.fromarray(rgba[...,:3]).save(root/f'{i}-rgb.png')
        pose=np.eye(4);pose[:3,3]=[i*.1,0,.5]
        row={'index':i if i<2 else 0,'time_s':i/8,'source_frame_index':i*3,'source_pts_s':i/8,
             'K':[[300,0,128],[0,300,128],[0,0,1]],'T_world_camera':pose.tolist()}
        if i<2:row.update(rgb=f'{i}-rgb.png',matte_rgba=f'{i}-rgba.png');train.append(row)
        else:row.update(rgba=f'{i}-rgba.png');held.append(row)
    document={'schema':'gen2sim_generated_video_observations_v1'if generated else'gen2sim_calibrated_observations_v1',
        'units':'m','frame':'asset local, +Z up','allowed_uses':['physics_diagnostic'],
        'scheme':'fixture','kind':'metadata_fixture','auxiliary_input':'Declared cameras/alpha/scale fixture',
        'calibrated_bounds_m':[[-.05,-.05,0],[.05,.05,.1]],'train':train,'heldout':held,
        'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha256(p)}for p in root.iterdir()},'background_srgb':[0,0,0]}
    if mesh:document['mesh_sha256']='a'*64
    if generated:document.update(coordinate_frame='reference model world, +Z up',pose_role='requested_target_assumption',
        reference_geometry_sha256='a'*64,training_alpha_source='actual_frame_derived',segmentation='fixture_frame_mask',source_model={'model':'fixture_generator'})
    write_json(root/'observations.json',document);return document


def fitted(root,*,generated=False,mesh=True):
    helpers()
    from appearance_gsplat_artifact import write_gsplat_npz_v2,COLOR_DIRECT_RGB
    root.mkdir(exist_ok=True);n=256;means=np.zeros((n,3),dtype=np.float32);means[:,0]=np.linspace(-.02,.02,n)
    means[:,2]=.05
    digest=write_gsplat_npz_v2(root/'gaussians.npz',color_encoding=COLOR_DIRECT_RGB,means_splat_m=means,
        quats_wxyz=np.tile(np.array([[1,0,0,0]],np.float32),(n,1)),scales_m=np.full((n,3),.005,np.float32),
        opacities=np.full(n,.5,np.float32),sh_coefficients=np.full((n,1,3),.2,np.float32))
    report={'status':'PASS','artifact_sha256':digest,'points':n,'updates':16,'seed':0,'scheme':'fixture','colour_encoding':COLOR_DIRECT_RGB}
    if generated:report.update(reference_geometry_sha256='a'*64,representation_scope='generated_video_reconstruction_diagnostic')
    else:report['source_mesh_sha256']='a'*64 if mesh else None
    write_json(root/'fit.json',report);return report


def test_mesh_property_snapshot_excludes_runtime_values(mesh_source,tmp_path):
    asset=imported(mesh_source,tmp_path);card=read_card(asset.root)
    card['physical_properties']['mass']=property_record(.2,unit='kg',source_kind='user_declared',status='declared',evidence=['physical target prior'])
    write_json(asset.root/'asset.metadata.json',card)
    record=read_json(asset.root/'mesh.json');document={'mesh_sha256':record['source']['identity']['sha256']}
    snapshot_mesh_properties(asset.root,record,document)
    assert set(document['asset_metadata'])=={'semantics','physical_properties'}
    assert document['asset_metadata']['physical_properties']['mass']['value']==.2
    assert document['metadata_provenance']['asset_id']==card['asset_id']
    document['mesh_sha256']='b'*64
    with pytest.raises(WorkflowError,match='snapshot differs'):check_observation_properties(document)


def test_mesh_free_gaussian_card_moves_with_calibration(tmp_path):
    obs=tmp_path/'obs';source_observations(obs,mesh=False)
    out=tmp_path/'gaussian';report=fitted(out,mesh=False);raw=(out/'gaussians.npz').read_bytes()
    card=write_gaussian_card(obs,out,report)
    assert card['asset_id']=='sha256:'+report['artifact_sha256']
    assert card['source']['source_geometry_sha256']is None
    assert card['physical_properties']['mass']['value']is None
    assert card['physical_properties']['center_of_mass']['frame']is None
    moved=tmp_path/'moved';shutil.copytree(out,moved);shutil.rmtree(obs);shutil.rmtree(out)
    assert read_card(moved)==card
    calibration=read_json(moved/'observation.calibration.json')
    assert len(calibration['train'])==2 and calibration['train'][1]['K'][0][0]==300
    assert calibration['train'][1]['source_frame_index']==3 and calibration['train'][1]['source_pts_s']==.125
    assert calibration['train'][1]['source_images']['rgb']['scope']=='relative to source observation artifact'
    assert (moved/'gaussians.npz').read_bytes()==raw


def test_generated_reference_facts_do_not_become_reconstruction_facts(tmp_path):
    obs=tmp_path/'obs';document=source_observations(obs,generated=True)
    document['asset_metadata']={'physical_properties':{'mass':property_record(.3,unit='kg',source_kind='measured',status='measured',evidence=['reference target measurement'])}}
    document['metadata_provenance']={'kind':'asset_card_snapshot','asset_id':'sha256:'+'a'*64}
    write_json(obs/'observations.json',document);out=tmp_path/'gaussian';report=fitted(out,generated=True)
    card=write_gaussian_card(obs,out,report,generated=True)
    assert card['asset_id']=='sha256:'+report['artifact_sha256']and card['asset_id']!='sha256:'+'a'*64
    assert card['geometry']['frame']=='reference model world, +Z up'
    assert card['physical_properties']['mass']['status']=='unknown'
    assert card['source']['reference_asset_properties']['physical_properties']['mass']['value']==.3
    assert card['source']['pose_role']=='requested_target_assumption'
    assert card['source']['generator']=={'model':'fixture_generator'}
    assert card['source']['observation_provenance']['training_alpha_source']=='actual_frame_derived'
    assert read_json(out/'observation.calibration.json')['alpha_provenance']['segmentation']=='fixture_frame_mask'
    assert card['scene_instances']==[]


@pytest.mark.parametrize('generated',[False,True])
def test_fit_entry_automatically_writes_card(tmp_path,monkeypatch,generated):
    from workflow import gaussian_nodes,generated_nodes
    obs=tmp_path/'obs';source_observations(obs,generated=generated);out=tmp_path/'output';out.mkdir()
    def worker(python,mode,request,output,timeout):fitted(output,generated=generated)
    owner=generated_nodes if generated else gaussian_nodes;monkeypatch.setattr(owner,'run_worker',worker)
    run=fit_generated_gaussian if generated else fit_gaussian
    kind='GeneratedVideoObservations'if generated else'CalibratedObservations'
    artifact=run({'python':'existing_fixture_worker','points':256,'updates':16,'seed':0},
        {'observations':Artifact(kind,obs,('physics_diagnostic',))},Context(tmp_path,out,'physics_diagnostic'))
    card=read_card(artifact.root)
    assert artifact.kind==('GeneratedGaussianAsset'if generated else'GaussianAsset')
    assert card['appearance']['point_count']==256


def test_bad_metadata_stops_before_gpu_worker(tmp_path,monkeypatch):
    from workflow import gaussian_nodes
    obs=tmp_path/'obs';document=source_observations(obs)
    document['asset_metadata']={'physical_properties':{'mass':property_record(.2,unit='g',source_kind='user_declared',status='declared',evidence=['input'])}}
    write_json(obs/'observations.json',document)
    monkeypatch.setattr(gaussian_nodes,'run_worker',lambda *a,**k:pytest.fail('GPU worker must not start'))
    with pytest.raises(WorkflowError,match='asset_metadata'):
        fit_gaussian({'python':'unused'},{'observations':Artifact('CalibratedObservations',obs,('physics_diagnostic',))},Context(tmp_path,tmp_path/'out','physics_diagnostic'))


def test_known_spatial_property_requires_an_explicit_frame():
    validate_overrides({'physical_properties':{'center_of_mass':property_record(unit='m')}})
    value=property_record([0,0,0],unit='m',source_kind='user_declared',status='declared',evidence=['input'])
    with pytest.raises(WorkflowError,match='asset_metadata'):validate_overrides({'physical_properties':{'center_of_mass':value}})


def test_postfit_card_rejects_another_observation_manifest(tmp_path):
    obs=tmp_path/'obs';source_observations(obs);out=tmp_path/'gaussian';report=fitted(out)
    report['observations_sha256']='b'*64
    with pytest.raises(WorkflowError,match='manifest identity differs'):write_gaussian_card(obs,out,report)
    report.pop('observations_sha256');report['training_frames']=8
    with pytest.raises(WorkflowError,match='training_frames differs'):write_gaussian_card(obs,out,report)


def test_property_updates_reuse_the_same_fit_but_camera_updates_do_not(tmp_path):
    obs=tmp_path/'obs';document=source_observations(obs);out=tmp_path/'gaussian';report=fitted(out)
    report.update(observations_sha256=sha256(obs/'observations.json'),fit_input_sha256=fit_input_identity(document))
    document['asset_metadata']={'semantics':{'category':property_record('mug',source_kind='user_declared',status='declared',evidence=['updated annotation'])}}
    write_json(obs/'observations.json',document)
    card=write_gaussian_card(obs,out,report)
    assert card['semantics']['category']['value']=='mug'and card['source']['property_annotations_updated_after_fit']
    document['train'][0]['K'][0][0]+=1;write_json(obs/'observations.json',document)
    with pytest.raises(WorkflowError,match='numerical input identity differs'):write_gaussian_card(obs,out,report)
