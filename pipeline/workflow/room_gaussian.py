"""Attach a world-metric, static Gaussian room without modifying the scene XML."""
from pathlib import Path
import shutil

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json


def check_parameters(p):
    if set(p) != {'source'} or not isinstance(p['source'], str) or not p['source']:
        raise WorkflowError('Room Gaussian attachment needs a source manifest')


def _source(p, base):
    path = (base / p['source']).resolve()
    doc = read_json(path)
    if (doc.get('schema') != 'gen2sim_static_room_gaussian_v1' or doc.get('coordinates') != 'mujoco_world_m'
            or doc.get('renderer','gsplat') not in ('gsplat','gs_playground')
            or not isinstance(doc.get('provenance'), dict) or not doc['provenance']
            or not isinstance(doc.get('allowed_uses'), list) or not doc['allowed_uses']
            or any(not isinstance(use,str) or not use for use in doc['allowed_uses'])):
        raise WorkflowError('Expected metric world Gaussian, documented placement and allowed uses')
    data = member(path.parent, doc['artifact'])
    if not data.is_file() or sha256(data) != doc['artifact_sha256']:
        raise WorkflowError('Room Gaussian does not match its manifest')
    return path, doc, data


def external_identity(p, base):
    path, doc, _ = _source(p, base)
    return {'manifest_sha256':sha256(path), 'artifact_sha256':doc['artifact_sha256']}


def attach_room_gaussian(p, inputs:dict[str,Artifact], context:Context):
    from .nodes import _bundle
    from .gaussian_nodes import helpers
    helpers()
    from appearance_gsplat_artifact import COLOR_DIRECT_RGB, load_gsplat_npz
    path, doc, data = _source(p, context.base)
    source = inputs['bundle']
    bundle = _bundle(source, context.use)
    if bundle.get('room_gaussian'):
        raise WorkflowError('Scene already has a static Gaussian room')
    if context.use not in doc['allowed_uses']:
        raise WorkflowError('Room Gaussian use is not admitted')
    raw = load_gsplat_npz(data, expected_sha256=doc['artifact_sha256'])
    if raw.sh_degree != 0 or raw.color_encoding != COLOR_DIRECT_RGB:
        raise WorkflowError('Static room compositing requires premultiplied linear-RGB Gaussians')
    for name in bundle['files']:
        target = member(context.output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member(source.root,name),target)
    directory = context.output/'room-gaussian'
    directory.mkdir()
    shutil.copyfile(data,directory/'gaussians.npz')
    shutil.copyfile(path,directory/'source.json')
    bundle['room_gaussian'] = {'artifact':'room-gaussian/gaussians.npz', 'artifact_sha256':raw.sha256,
                              'point_count':raw.point_count, 'coordinates':'mujoco_world_m',
                              'renderer':doc.get('renderer','gsplat')}
    bundle['allowed_uses'] = [use for use in bundle['allowed_uses'] if use in doc['allowed_uses']]
    for path in sorted(directory.iterdir()):
        bundle['files'][path.relative_to(context.output).as_posix()] = {'sha256':sha256(path),'bytes':path.stat().st_size}
    write_json(context.output/'bundle.json',bundle)
    return Artifact('SceneBundle', context.output, tuple(bundle['allowed_uses']))


def registry():
    return {'attach_room_gaussian':NodeType({'bundle':'SceneBundle'},'SceneBundle',attach_room_gaussian,
                                           check_parameters,external_identity)}
