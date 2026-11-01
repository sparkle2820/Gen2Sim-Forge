"""Observation-property snapshots and standalone Gaussian asset provenance."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

from .asset_metadata import (FILENAME,SCHEMA_NAME,_SEMANTICS,_PHYSICS,property_record,
                            read_card,validate_card,validate_overrides)
from .engine import WorkflowError,member,read_json,sha256,write_json


def fit_input_identity(document: dict) -> str:
    """Property annotations are not numerical Gaussian optimization inputs."""
    payload={k:v for k,v in document.items()if k not in ('asset_metadata','metadata_provenance')}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def check_observation_properties(document: dict) -> None:
    validate_overrides(document.get('asset_metadata',{}))
    geometry=document.get('mesh_sha256')
    if geometry is not None and (not isinstance(geometry,str)or not re.fullmatch('[0-9a-f]{64}',geometry)):
        raise WorkflowError('Declared observation geometry identity must be a SHA256 or null')
    provenance=document.get('metadata_provenance',{})
    if not isinstance(provenance,dict):raise WorkflowError('metadata_provenance must be an object')
    if provenance.get('kind')=='asset_card_snapshot':
        if not isinstance(geometry,str)or provenance.get('asset_id')!='sha256:'+geometry:
            raise WorkflowError('Observation property snapshot differs from its source asset')


def snapshot_mesh_properties(source_root: str | Path,record: dict,document: dict) -> None:
    """Copy only asset facts; runtime-instance values and file references stay separate."""
    if not(Path(source_root)/FILENAME).is_file():
        document['asset_metadata']=copy.deepcopy(record['source'].get('asset_metadata',{}))
        document['metadata_provenance']={'kind':'source_manifest_declaration',
            'generator':copy.deepcopy(record['source'].get('generator',{}))}
    else:
        card=read_card(source_root)
        document['asset_metadata']={key:copy.deepcopy(card[key])for key in ('semantics','physical_properties')}
        document['metadata_provenance']={'kind':'asset_card_snapshot','asset_id':card['asset_id'],
            'card_sha256':sha256(Path(source_root)/FILENAME),
            'generator':copy.deepcopy(card['source'].get('generator',{})),
            'source_geometry':copy.deepcopy(card['geometry']),
            'scope':'Asset properties only; scene-instance benchmark settings excluded'}
    check_observation_properties(document)


def _calibration(document: dict,source_root: Path,generated: bool) -> dict:
    identities={**document.get('files',{}),**document.get('decoded_files',{})}
    groups={}
    for split in ('train','heldout'):
        rows=[]
        for row in document.get(split,[]):
            current={k:copy.deepcopy(v)for k,v in row.items()if k not in ('rgb','matte_rgba','rgba')}
            current['source_images']={key:{'uri':row[key],'identity':identities.get(row[key]),
                'scope':'relative to source observation artifact'}for key in ('rgb','matte_rgba','rgba')if key in row}
            rows.append(current)
        groups[split]=rows
    return {'schema':'gen2sim_gaussian_calibration_v1','units':document['units'],
        'coordinate_frame':document.get('coordinate_frame',document.get('frame')),
        'camera_frame':document.get('camera_frame','OpenGL c2w, +X right, +Y up, -Z forward'),
        'pose_role':document.get('pose_role','declared_controlled_cameras'),
        'auxiliary_input':document.get('auxiliary_input'),
        'alpha_provenance':{key:copy.deepcopy(document[key])for key in ('training_alpha_source','segmentation')if key in document},
        'camera_provenance':{key:copy.deepcopy(document[key])for key in ('recovered_camera_source','alignment_scope','camera_rotation_quantization_max_correction')if key in document},
        'source_observations_sha256':sha256(Path(source_root)/'observations.json'),
        'source_video':({'uri':document['video'],'identity':identities.get(document['video']),
                         'scope':'relative to source observation artifact'}if document.get('video')else None),
        'reference_geometry_role':'camera/scale assistance only'if generated else(
            'declared source asset'if document.get('mesh_sha256')else'no source mesh declared'),
        **groups}


def write_gaussian_card(observations_root: str | Path,output: str | Path,fit: dict,*,generated: bool=False) -> dict:
    """Describe exported arrays and explicit priors without fitting or inferring physics."""
    import numpy as np
    output=Path(output);observations_root=Path(observations_root)
    document=read_json(observations_root/'observations.json');check_observation_properties(document)
    observations_digest=sha256(observations_root/'observations.json')
    input_signature=fit_input_identity(document)
    if fit.get('fit_input_sha256')is not None and fit['fit_input_sha256']!=input_signature:
        raise WorkflowError('Gaussian fit numerical input identity differs')
    if fit.get('fit_input_sha256')is None and fit.get('observations_sha256')is not None and fit['observations_sha256']!=observations_digest:
        raise WorkflowError('Gaussian fit observation manifest identity differs')
    for key,actual in [('scheme',document.get('scheme')),('training_frames',len(document.get('train',[]))),
                       ('heldout_views',len(document.get('heldout',[]))),('pose_role',document.get('pose_role'))]:
        if key in fit and fit[key]!=actual:raise WorkflowError('Gaussian fit observation '+key+' differs')
    identity=fit.get('reference_geometry_sha256')if generated else fit.get('source_mesh_sha256')
    if identity!=document.get('mesh_sha256')or(generated and not identity):
        raise WorkflowError('Gaussian metadata source identity differs from observations')
    path=output/'gaussians.npz';digest=sha256(path)
    if digest!=fit['artifact_sha256']:raise WorkflowError('Gaussian metadata artifact identity differs')
    with np.load(path,allow_pickle=False)as arrays:
        means=arrays['means_splat_m'].copy()
    if means.ndim!=2 or means.shape[1]!=3 or not len(means)or not np.isfinite(means).all():
        raise WorkflowError('Gaussian metadata needs finite exported point centres')
    if len(means)!=fit['points']:raise WorkflowError('Gaussian metadata point count differs from fit')
    frame='reference model world, +Z up'if generated else'asset local, +Z up'
    semantics={key:property_record()for key in _SEMANTICS['properties']}
    physical={key:property_record(unit=spec['allOf'][1]['properties']['unit']['const'])
              for key,spec in _PHYSICS['properties'].items()}
    # A reconstruction does not establish the object's physical COM/inertia frame.
    hints=document.get('asset_metadata',{})
    reference_properties=None
    if generated and document.get('metadata_provenance',{}).get('kind')=='asset_card_snapshot':
        reference_properties=copy.deepcopy(hints);hints={}
    semantics.update(copy.deepcopy(hints.get('semantics',{})))
    physical.update(copy.deepcopy(hints.get('physical_properties',{})))
    calibration=_calibration(document,observations_root,generated)
    write_json(output/'observation.calibration.json',calibration)
    origin=document.get('generator')or document.get('metadata_provenance',{}).get('generator')or document.get('source_model')
    generator=copy.deepcopy(origin)if isinstance(origin,dict)else({'model_identifier':origin}if isinstance(origin,str)else{})
    source={'kind':'generated_video_gaussian'if generated else'calibrated_observation_gaussian',
        'generator':generator,
        'observation_manifest_sha256':calibration['source_observations_sha256'],
        'fit_input_binding':'fit_receipt_input_signature'if fit.get('fit_input_sha256')else(
            'fit_receipt_manifest_identity'if fit.get('observations_sha256')else'legacy_receipt_consistent_fields; original manifest identity absent'),
        'observation_manifest_at_fit':fit.get('observations_sha256'),
        'property_annotations_updated_after_fit':bool(fit.get('observations_sha256')and fit['observations_sha256']!=observations_digest),
        'camera_calibration':'observation.calibration.json',
        'pose_role':calibration['pose_role'],'auxiliary_input':calibration['auxiliary_input'],
        'source_model':copy.deepcopy(document.get('source_model')),
        'observation_provenance':{key:copy.deepcopy(document[key])for key in ('kind','rgb_source','input_scope','training_alpha_source','segmentation')if key in document},
        'metadata_provenance':copy.deepcopy(document.get('metadata_provenance',{})),
        'reference_asset_properties':reference_properties,
        'fit_settings':{k:fit[k]for k in ('points','updates','seed','scheme')if k in fit}}
    source['reference_geometry_sha256'if generated else'source_geometry_sha256']=identity
    source['geometry_identity_role']='camera/scale reference only'if generated else(
        'declared source asset'if identity else'no source mesh; Gaussian artifact identity')
    card={'schema':SCHEMA_NAME,'asset_id':'sha256:'+(identity if identity and not generated else digest),
        'source':source,'geometry':{'units':'m','frame':frame,
            'bounds':[means.min(axis=0).tolist(),means.max(axis=0).tolist()],
            'bounds_kind':'Gaussian point-centre envelope; not a physical surface or collision volume',
            'normalization':{'calibrated_bounds_m':document['calibrated_bounds_m'],
                'source_geometry':copy.deepcopy(document.get('metadata_provenance',{}).get('source_geometry')),
                'pose_role':calibration['pose_role']}},
        'semantics':semantics,'appearance':{'colour_encoding':fit.get('colour_encoding'),
            'point_count':len(means),'representation_scope':fit.get('representation_scope','known_camera_reference_fit')},
        'physical_properties':physical,'representations':[
            {'kind':'gaussian','path':'gaussians.npz','sha256':digest,'frame':frame},
            {'kind':'source_calibration','path':'observation.calibration.json','sha256':sha256(output/'observation.calibration.json'),'frame':frame},
            {'kind':'fit_receipt','path':'fit.json','sha256':sha256(output/'fit.json'),'frame':frame}],
        'scene_instances':[],'external_conformance':{'status':'reference_only','validator_run':False}}
    validate_card(card,output);write_json(output/FILENAME,card)
    return card


def preserve_attached_provenance(gaussian_root: str | Path,output: str | Path,document: dict) -> None:
    """Keep source-camera/attribute provenance while bound arrays use body coordinates."""
    import shutil
    gaussian_root,output=Path(gaussian_root),Path(output)
    if not(gaussian_root/FILENAME).is_file():return
    card=read_card(gaussian_root)
    from .asset_observation_nodes import source_identity
    binding=next(b for b in document['asset_bindings']if b['slot']==document['gaussian_appearance']['slot'])
    expected='sha256:'+source_identity({'source':binding['source_mesh']})
    if card['asset_id']!=expected:
        raise WorkflowError('Attached Gaussian metadata belongs to another source asset')
    calibration=gaussian_root/'observation.calibration.json'
    if calibration.is_file():shutil.copyfile(calibration,output/'appearance/observation.calibration.json')
    record={'source_card_sha256':sha256(gaussian_root/FILENAME),'source_asset_id':card['asset_id'],
        'source':card['source'],'source_geometry':card['geometry'],
        'source_semantics':card['semantics'],'source_physical_properties':card['physical_properties'],
        'scope':'Source reconstruction provenance; scene asset facts and selected physics retain their own owners'}
    write_json(output/'appearance/gaussian-source-provenance.json',record)
    document['gaussian_appearance']['source_provenance']='appearance/gaussian-source-provenance.json'
    if calibration.is_file():document['gaussian_appearance']['source_calibration']='appearance/observation.calibration.json'
