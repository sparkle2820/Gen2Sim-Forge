"""Explicit generated-observation provenance before shared Gaussian optimization."""
from pathlib import Path
import re
import shutil

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json
from .gaussian_nodes import fit_parameters, gpu_identity, run_worker
from .nodes import _source_parameters


def generated_document(path: Path, use: str | None = None) -> dict:
    import numpy as np
    from PIL import Image
    doc = read_json(path)
    if doc.get('schema') != 'gen2sim_generated_video_observations_v1':
        raise WorkflowError('Expected generated-video observations with explicit camera provenance')
    if doc.get('pose_role') not in ('requested_target_assumption', 'vggt_reference_aligned'):
        raise WorkflowError('Declare requested target assumptions or reference-aligned recovered cameras')
    if doc.get('units') != 'm' or doc.get('coordinate_frame') != 'reference model world, +Z up':
        raise WorkflowError('Explicit metric reference frame required')
    if use is not None and use not in doc.get('allowed_uses', []):
        raise WorkflowError('Generated source use is not admitted')
    from .gaussian_metadata import check_observation_properties
    check_observation_properties(doc)
    if (doc.get('training_alpha_source') != 'actual_frame_derived'
            or not doc.get('segmentation') or not doc.get('auxiliary_input')):
        raise WorkflowError('Actual-frame-derived alpha and calibration assistance must be explicit')
    reference = doc.get('reference_geometry_sha256', '')
    if not re.fullmatch('[0-9a-f]{64}', reference) or doc.get('mesh_sha256') != reference:
        raise WorkflowError('Reference geometry identity must be explicit and consistent')
    files = doc.get('files', {})
    if not files:
        raise WorkflowError('Generated observations require bound file identities')
    for name, identity in files.items():
        target = member(path.parent, name)
        if (not target.is_file() or target.stat().st_size != identity.get('bytes')
                or sha256(target) != identity.get('sha256')):
            raise WorkflowError(f'Generated observation member identity differs: {name}')
    if doc['pose_role'] == 'vggt_reference_aligned':
        if doc.get('recovered_camera_source') not in files or not doc.get('alignment_scope'):
            raise WorkflowError('Recovered cameras require bound original matrices and alignment scope')
    bounds = np.asarray(doc.get('calibrated_bounds_m'), dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise WorkflowError('Reference bounding volume must have positive metric extents')
    if not 2 <= len(doc.get('train', [])) <= 120 or not doc.get('heldout'):
        raise WorkflowError('Bounded training observations and independent reference views required')
    poses = {'train': [], 'heldout': []}
    for split in poses:
        for index, row in enumerate(doc[split]):
            if row.get('index') != index:
                raise WorkflowError('Generated observation indices must retain their order')
            keys = ('rgb', 'matte_rgba') if split == 'train' else ('rgba',)
            for key in keys:
                if row.get(key) not in files:
                    raise WorkflowError(f'Unbound generated observation {key}')
                with Image.open(member(path.parent, row[key])) as image:
                    expected_mode = 'RGB' if key == 'rgb' else 'RGBA'
                    if image.size != (256, 256) or image.mode != expected_mode:
                        raise WorkflowError('Shared Gaussian consumer requires explicit 256px RGB/RGBA')
            pose, K = np.asarray(row['T_world_camera']), np.asarray(row['K'])
            if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                    or not np.allclose(pose[3], [0,0,0,1], atol=1e-6, rtol=0)
                    or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=2e-5, rtol=0)
                    or abs(np.linalg.det(pose[:3,:3])-1) > 2e-5):
                raise WorkflowError('Generated camera must be a proper OpenGL c2w transform')
            if (K.shape != (3,3) or not np.isfinite(K).all() or K[0,0] <= 0 or K[1,1] <= 0
                    or not np.allclose(K, [[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]], atol=1e-8, rtol=0)):
                raise WorkflowError('Generated camera K must be a zero-skew pinhole matrix')
            poses[split].append(pose)
    if any(np.allclose(a, b, atol=1e-6, rtol=0) for a in poses['train'] for b in poses['heldout']):
        raise WorkflowError('Independent reference camera overlaps a training camera')
    return doc


def generated_identity(parameters: dict, base: Path) -> dict:
    path = (base / parameters['source']).resolve()
    doc = generated_document(path)
    return {'source': sha256(path), 'files': doc['files']}


def import_generated_observations(parameters: dict, inputs: dict, context: Context) -> Artifact:
    import numpy as np
    path = (context.base / parameters['source']).resolve()
    doc = generated_document(path, context.use)
    for name in doc['files']:
        target = member(context.output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member(path.parent, name), target)
    correction=0.
    for row in doc['train']+doc['heldout']:
        pose=np.asarray(row['T_world_camera'],dtype=float)
        u,_,vt=np.linalg.svd(pose[:3,:3]);rotation=u@vt
        delta=float(np.max(np.abs(rotation-pose[:3,:3])))
        if np.linalg.det(rotation)<=0 or delta>2e-6:
            raise WorkflowError('Camera rotation canonicalization exceeds the admitted numerical bound')
        row['source_T_world_camera']=row['T_world_camera']
        pose[:3,:3]=rotation;row['T_world_camera']=pose.tolist()
        correction=max(correction,delta)
    doc['camera_rotation_quantization_max_correction']=correction
    write_json(context.output / 'observations.json', doc)
    return Artifact('GeneratedVideoObservations', context.output, tuple(doc['allowed_uses']))


def fit_generated_gaussian(parameters: dict, inputs: dict, context: Context) -> Artifact:
    source = inputs['observations']
    generated_document(source.root / 'observations.json', context.use)
    run_worker(parameters['python'], 'fit_generated', {'observations': str(source.root),
               'output': str(context.output), 'parameters': parameters}, context.output, 600)
    result = read_json(context.output / 'fit.json')
    if result.get('status') != 'PASS' or result.get('representation_scope') != 'generated_video_reconstruction_diagnostic':
        raise WorkflowError('Generated Gaussian provenance receipt differs')
    from .gaussian_metadata import write_gaussian_card
    write_gaussian_card(source.root,context.output,result,generated=True)
    return Artifact('GeneratedGaussianAsset', context.output, source.allowed_uses)


def generated_registry() -> dict:
    return {
        'import_generated_observations': NodeType({}, 'GeneratedVideoObservations', import_generated_observations, _source_parameters, generated_identity),
        'fit_generated_gaussian': NodeType({'observations': 'GeneratedVideoObservations'}, 'GeneratedGaussianAsset', fit_generated_gaussian, fit_parameters, gpu_identity),
    }
