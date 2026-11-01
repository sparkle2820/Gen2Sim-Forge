"""Actual common import and independent metadata consumers, including unknowns."""
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from workflow.asset_metadata import FILENAME, property_record, read_card, validate_card, validate_overrides
from workflow.engine import WorkflowError, read_json, write_json
from workflow.job import job_document, run_job
from workflow.test_mesh_nodes import mesh_source, imported


def declared(value,unit=None,frame=None):
    return property_record(value,unit=unit,frame=frame,source_kind='user_declared',
                           status='declared',evidence=['Provided fixture specification'])


def mesh_job(source,metadata):
    return {'schema':'gen2sim_job_v1','producer_budget':{'max_create_requests':0,'max_plan_requests':0},
        'workflow':{'schema':'gen2sim_workflow_v1','use':'physics_diagnostic','nodes':[
            {'id':'mesh','op':'import_mesh','inputs':{},'parameters':{'source':{'$input':'asset'},'scale':1,
                'T_asset_source':[[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]}}]},
        'outputs':{'mesh':'mesh'},'items':[{'id':'asset','inputs':{'asset':{'kind':'solid_glb',
            'path':str(source/'asset.glb'),'units':'m','rgba':[.1,.4,.7,1],
            'allowed_uses':['physics_diagnostic'],'asset_metadata':metadata}}}]}


def test_unknown_import_is_a_complete_card_and_relocates(mesh_source,tmp_path):
    artifact=imported(mesh_source,tmp_path);card=read_card(artifact.root)
    assert card['physical_properties']['mass']['value']is None
    assert card['physical_properties']['mass']['source_kind']=='unknown'
    assert card['semantics']['category']['status']=='unknown'
    assert card['scene_instances']==[]
    assert card['geometry']['units']=='m'
    moved=tmp_path/'moved';shutil.copytree(artifact.root,moved);shutil.rmtree(artifact.root)
    assert read_card(moved)==card


def test_public_job_preserves_declared_properties_and_original_bytes(mesh_source,tmp_path):
    original=(mesh_source/'asset.glb').read_bytes()
    hints={'semantics':{'category':declared('box'),'application_contexts':declared(['tabletop_manipulation'])},
        'physical_properties':{'mass':declared(.2,'kg'),
            'center_of_mass':declared([.1,.2,-.3],'m','glTF scene, +Y up')}}
    path=tmp_path/'job.json';write_json(path,mesh_job(mesh_source,hints))
    result=run_job(path,tmp_path/'work');assert result['status']=='COMPLETED'
    item_path=tmp_path/'work'/result['items'][0]['result'];item=read_json(item_path)
    root=item_path.parent/item['artifacts']['mesh']['path'];card=read_card(root)
    assert card['semantics']['category']==hints['semantics']['category']
    assert card['physical_properties']['mass']==hints['physical_properties']['mass']
    assert card['physical_properties']['center_of_mass']==hints['physical_properties']['center_of_mass']
    assert (root/'raw.glb').read_bytes()==original==(mesh_source/'asset.glb').read_bytes()
    assert card['physical_properties']['density']['status']=='unknown'


@pytest.mark.parametrize('change',[
    {'source_kind':'model_estimate','status':'measured'},
    {'source_kind':'unknown','status':'unknown'},
    {'evidence':[]}, {'unit':'g'}, {'value':float('nan')},
])
def test_bad_physical_claims_are_rejected_before_execution(mesh_source,tmp_path,change):
    mass=declared(.2,'kg');mass.update(change)
    path=tmp_path/'job.json';write_json(path,mesh_job(mesh_source,{'physical_properties':{'mass':mass}}))
    with pytest.raises(WorkflowError,match='asset_metadata'):job_document(path)


def test_file_identity_is_validated_at_metadata_consumer(mesh_source,tmp_path):
    artifact=imported(mesh_source,tmp_path);card=read_card(artifact.root)
    target=artifact.root/card['representations'][0]['path'];target.write_bytes(b'changed visual')
    with pytest.raises(WorkflowError,match='representation differs'):read_card(artifact.root)


def test_runtime_inheritance_cannot_be_labelled_measured(mesh_source,tmp_path):
    artifact=imported(mesh_source,tmp_path);card=copy.deepcopy(read_card(artifact.root))
    mass=property_record(.1,unit='kg',source_kind='benchmark_inherited',status='measured',evidence=['legacy scene'])
    card['physical_properties']['mass']=mass
    with pytest.raises(WorkflowError,match='Invalid asset metadata'):validate_card(card)


@pytest.mark.parametrize('kind',['vlm_blender','ark3d'])
def test_ready_producer_hints_reach_the_common_source(mesh_source,tmp_path,monkeypatch,kind):
    from workflow.job import _prepare
    from workflow import cad_producer,providers
    hints={'semantics':{'category':declared('box')}}
    source={'kind':kind,'allowed_uses':['physics_diagnostic'],'asset_metadata':hints}
    if kind=='vlm_blender':
        monkeypatch.setattr(cad_producer,'prepare',lambda *a,**k:{'asset':mesh_source/'asset.glb',
            'rgba':[.1,.4,.7,1.],'provenance':{'plan_origin':'declared_fixture'},
            'builder_sha256':'a'*64,'render_mode':'preview','rendered_frames':0})
    else:
        monkeypatch.setattr(providers,'prepare',lambda *a,**k:mesh_source/'asset.glb')
        source.update(request={'model':'hyper3d-gen2-260112'},mesh_source={'units':'undeclared',
            'allowed_uses':['physics_diagnostic'],'scale_provenance':'fixture prior','functional_axis':{'up':[0,1,0]}})
    (tmp_path/'prepared').mkdir()
    path=_prepare(source,tmp_path,tmp_path/'prepared','physics_diagnostic',{})
    assert read_json(Path(path))['asset_metadata']==hints
