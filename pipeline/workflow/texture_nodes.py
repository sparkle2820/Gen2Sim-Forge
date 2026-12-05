"""Opaque textured import with an explicit per-artifact functional-frame contract.

This node prepares visual and collision-input derivatives. It does not decompose
convex parts or bind a task scene, and its type cannot enter the solid-colour path.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import time
import traceback

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json
from .mesh_nodes import _bind_parameters, _coacd_module, _mesh_parameters


def _helpers():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import _modpath
    _modpath.setup()
    import textured_mesh_adapter
    import libero_msh
    import source_mesh_audit
    return textured_mesh_adapter,libero_msh,source_mesh_audit


def _parameters(value: dict) -> None:
    # The scale acts on baked scene coordinates before the proper rigid transform.
    geometry = {k:v for k,v in value.items() if k != 'png_compression_level'}
    _mesh_parameters(geometry)
    level = value.get('png_compression_level',6)
    if type(level) is not int or not 0 <= level <= 9:
        raise WorkflowError('png_compression_level must be an integer in0..9')


def _bound_reference(root: Path, source: Path, reference: str, files: dict) -> Path:
    target=member(source.parent,reference)
    if not target.is_relative_to(root.resolve()):
        raise WorkflowError('Textured dependency escapes the source packet')
    name=target.relative_to(root.resolve()).as_posix()
    if name not in files:
        raise WorkflowError(f'Textured dependency is unbound: {name}')
    return target


def _dependencies(root: Path, mesh: Path, files: dict) -> None:
    """Admit embedded GLB or OBJ/MTL with explicitly bound contained references."""
    if mesh.suffix.lower()=='.glb':
        payload=mesh.read_bytes()
        if (len(payload)<20 or payload[:4]!=b'glTF'
                or struct.unpack_from('<II',payload,4)!=(2,len(payload))):
            raise WorkflowError('Expected a version-2 GLB container')
        length,kind=struct.unpack_from('<II',payload,12)
        if kind!=0x4e4f534a or 20+length>len(payload):
            raise WorkflowError('GLB JSON chunk is absent or truncated')
        document=json.loads(payload[20:20+length])
        for item in document.get('buffers',[])+document.get('images',[]):
            uri=item.get('uri')
            if uri is not None and not uri.startswith('data:'):
                raise WorkflowError('This route requires self-contained GLB image/buffer data')
        return
    if mesh.suffix.lower()!='.obj':
        raise WorkflowError('Textured source must be self-contained GLB or bound OBJ/MTL')
    materials=[]
    for line in mesh.read_text(encoding='utf-8').splitlines():
        tokens=shlex.split(line,comments=True)
        if tokens and tokens[0].lower()=='mtllib':
            if len(tokens)!=2:
                raise WorkflowError('This OBJ route requires one contained MTL per mtllib statement')
            materials.append(_bound_reference(root,mesh,tokens[1],files))
    if not materials:
        raise WorkflowError('Textured OBJ requires a bound MTL')
    for material in materials:
        for line in material.read_text(encoding='utf-8').splitlines():
            tokens=shlex.split(line,comments=True)
            if tokens and (tokens[0].lower().startswith('map_')
                           or tokens[0].lower() in ('bump','disp','decal','norm')):
                if len(tokens)!=2 or tokens[1].startswith('-'):
                    raise WorkflowError('This MTL route requires plain contained image references without map options')
                _bound_reference(root,material,tokens[1],files)


def _document(path: Path, parameters: dict, use: str | None = None) -> dict:
    import numpy as np
    document=read_json(path)
    if (document.get('schema')!='gen2sim_textured_mesh_source_v1'
            or document.get('representation')!='opaque_textured_mesh'
            or document.get('source_units') not in ('m','undeclared')):
        raise WorkflowError('Expected a scoped opaque textured source with declared source-unit status')
    uses=document.get('allowed_uses')
    if not isinstance(uses,list) or not uses or any(not isinstance(v,str) or not v for v in uses):
        raise WorkflowError('allowed_uses must contain explicit nonempty use names')
    if use is not None and use not in uses:
        raise WorkflowError(f'Source use is not admitted: {use}')
    if not isinstance(document.get('scale_provenance'),str) or not document['scale_provenance'].strip():
        raise WorkflowError('Explicit metric scale provenance required')
    axis=document.get('functional_axis')
    if (not isinstance(axis,dict) or set(axis)!={'up','frame','status','evidence'}
            or axis['frame']!='baked source scene'
            or axis['status'] not in ('declared_prior','artifact_verified')
            or not isinstance(axis['evidence'],str) or not axis['evidence'].strip()):
        raise WorkflowError('Explicit per-artifact functional axis, evidence and prior/verified status required')
    up=np.asarray(axis['up'],dtype=float)
    if up.shape!=(3,) or not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up),1,atol=1e-10,rtol=0):
        raise WorkflowError('Functional up must be a finite signed unit vector in baked source coordinates')
    rotation=np.asarray(parameters['T_asset_source'],dtype=float)[:3,:3]
    if not np.allclose(rotation@up,[0,0,1],atol=1e-10,rtol=0):
        raise WorkflowError('Declared functional up must map to asset +Z under T_asset_source')
    files=document.get('files')
    if not isinstance(files,dict) or not files or document.get('mesh') not in files:
        raise WorkflowError('Textured source files must bind the mesh and all external dependencies')
    for name,identity in files.items():
        target=member(path.parent,name)
        if (not isinstance(identity,dict) or set(identity)!={'bytes','sha256'}
                or not target.is_file() or target.stat().st_size!=identity['bytes']
                or sha256(target)!=identity['sha256']):
            raise WorkflowError(f'Textured member identity differs: {name}')
    _dependencies(path.parent.resolve(),member(path.parent,document['mesh']),files)
    return document


def _identity(parameters: dict, base: Path) -> object:
    path=(base/parameters['source']).resolve()
    document=_document(path,parameters)
    modules=_helpers()
    return {'manifest':sha256(path),'files':document['files'],
            'implementation':{Path(m.__file__).name:sha256(Path(m.__file__)) for m in modules},
            'runtime':{name:importlib.metadata.version(name) for name in ('trimesh','numpy','Pillow')}}


def _coacd_parameters(value: dict) -> None:
    from .mesh_nodes import _coacd_parameters as check
    check(value)


def _coacd_identity(parameters: dict, base: Path) -> object:
    module=_coacd_module()
    return {'coacd':importlib.metadata.version('coacd'),'trimesh':importlib.metadata.version('trimesh'),
            'implementation':sha256(Path(module.__file__))}


def _retry_preprocess_mode(initial: str, attempt: int, returncode: int, stderr: str) -> str | None:
    """Return the sole admitted retry mode; all other native failures are terminal."""
    if attempt == 0 and initial == 'off' and returncode != 0 and 'Intersection error' in stderr:
        return 'on'
    return None


def _coacd_worker() -> int:
    """Child-only native CoACD entry point; never called by the workflow parent."""
    import coacd
    import numpy as np
    source=Path(sys.argv[2]).resolve(); destination=Path(sys.argv[3]).resolve()
    options=json.loads(Path(sys.argv[4]).read_text(encoding='utf-8'))
    coacd.set_log_level('error')
    _coacd_module().run_one(source,destination,np.ones(3),options,repair_numerical_convexity=True)
    return 0


def decompose_textured_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    """Run conditional CoACD on the transformed collision input in an isolated child."""
    import numpy as np
    started=time.monotonic()
    _coacd_parameters(parameters)
    source=inputs['mesh']
    record=read_json(source.root/'mesh.json')
    if record.get('schema') != 'gen2sim_textured_mesh_asset_v1':
        raise WorkflowError('Textured collision decomposition requires TexturedMeshAsset')
    collision_source=source.root/'collision-input.obj'
    expected=record.get('collision_derivative',{}).get('collision_source_sha256')
    if not collision_source.is_file() or not expected or sha256(collision_source) != expected:
        raise WorkflowError('Textured collision input identity differs')
    initial=record.get('collision_derivative',{}).get('preprocess_mode')
    if initial not in ('off','on'):
        raise WorkflowError('Textured collision input needs an explicit off/on preprocess mode')
    shutil.copyfile(collision_source,context.output/'collision-input.obj')
    visual_texture=source.root/record.get('base_color','source-visual/base-color.png')
    for name,path in (('visual.msh',source.root/'visual.msh'),('base-color.png',visual_texture)):
        if not path.is_file():
            raise WorkflowError(f'Textured source member is missing: {name}')
        shutil.copyfile(path,context.output/name)
    for directory in ('raw','source-visual'):
        path=source.root/directory
        if path.is_dir(): shutil.copytree(path,context.output/directory)
    options_base=dict(parameters,preprocess_mode=initial,preprocess_resolution=50,resolution=2000,
                     mcts_nodes=10,mcts_iterations=30,mcts_max_depth=3,pca=False,merge=True,
                     decimate=False,max_ch_vertex=256,extrude=False,extrude_margin=0.01,
                     apx_mode='ch',real_metric=False)
    attempts=[]; selected=None; mode=initial
    route=record.get('collision_route')
    elapsed_before=0.0 if route is None else float(route['elapsed_seconds'])
    calls_before=0 if route is None else int(route['coacd_calls'])
    call_limit=2 if route is None else int(route['max_coacd_calls'])
    def save_route(status, error=None):
        if route is not None:
            route.update(status=status,elapsed_seconds=elapsed_before+time.monotonic()-started,
                         coacd_calls=calls_before+len(attempts),coacd_attempts=attempts)
            if error is not None: route['error']=error
            write_json(context.output/'collision-route.json',route)
    def fail(message):
        save_route('FAILED',message)
        raise WorkflowError(message)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    package_root=Path(__file__).resolve().parents[1]
    env['PYTHONPATH']=os.pathsep.join([str(package_root),str(package_root/'assets'),env.get('PYTHONPATH','')])
    for index in range(min(2,max(0,call_limit-calls_before))):
        remaining=420.0 if route is None else float(route['cpu_budget_seconds'])-elapsed_before-(time.monotonic()-started)
        if remaining<=0:
            fail('Collision route exhausted cumulative CPU wall-clock budget')
        timeout=min(420.0,remaining)
        attempt_started=time.monotonic()
        attempt_dir=context.output/f'coacd-attempt-{index}'
        options=dict(options_base,preprocess_mode=mode)
        option_path=context.output/f'coacd-{index}.json';write_json(option_path,options)
        try:
            completed=subprocess.run([sys.executable,'-m','workflow.texture_nodes','--coacd-worker',
                                      str(context.output/'collision-input.obj'),str(attempt_dir),str(option_path)],
                                     capture_output=True,text=True,env=env,timeout=timeout)
            error=None
        except subprocess.TimeoutExpired as exc:
            completed=None;error=f'TimeoutExpired after {timeout}s: {exc}'
        stdout='' if completed is None else completed.stdout
        stderr=error or ('' if completed is None else completed.stderr)
        (context.output/f'coacd-{index}.stdout').write_text(stdout,encoding='utf-8',newline='\n')
        (context.output/f'coacd-{index}.stderr').write_text(stderr,encoding='utf-8',newline='\n')
        code=-1 if completed is None else completed.returncode
        row={'attempt':index,'preprocess_mode':mode,'returncode':code,
             'stdout':f'coacd-{index}.stdout','stderr':f'coacd-{index}.stderr',
             'options':f'coacd-{index}.json','elapsed_seconds':time.monotonic()-attempt_started,
             'timeout_seconds':timeout,'error':stderr[-1500:] if code else None}
        attempts.append(row)
        save_route('RUNNING')
        if completed is not None and completed.returncode == 0:
            manifest=attempt_dir/'manifest.json'
            if not manifest.is_file():
                fail('CoACD child exited 0 without manifest.json')
            result=read_json(manifest)
            if result.get('source_sha256') != sha256(context.output/'collision-input.obj'):
                fail('CoACD source identity differs from collision input')
            if result.get('part_count',0) < 1 or result['part_count'] > parameters['max_convex_hull']:
                fail('CoACD part count exceeds the declared budget')
            for part in result.get('parts',[]):
                part_path=attempt_dir/part.get('file','')
                if not part_path.is_file() or sha256(part_path) != part.get('sha256'):
                    fail('CoACD hull identity differs')
                if not part.get('watertight') or not part.get('convex'):
                    fail('CoACD hull failed convexity/watertight checks')
            selected=(attempt_dir,result);break
        retry=_retry_preprocess_mode(initial,index,code,stderr)
        if retry is None:
            fail(f'CoACD child failed on attempt {index}: {stderr[-1500:]}')
        mode=retry
    if selected is None:
        fail('CoACD exhausted its admitted cumulative worker budget')
    canonical=context.output/'collision';shutil.copytree(selected[0],canonical)
    record=dict(record,schema='gen2sim_collision_asset_v1',coacd=selected[1],
                collision_attempts=attempts,
                collision_runtime=_coacd_identity(parameters,context.base),
                source_asset_identity=record.get('source'))
    from .asset_metadata import carry_card
    carry_card(source.root,context.output,record)
    if route is not None and elapsed_before+time.monotonic()-started>=route['cpu_budget_seconds']:
        fail('Collision route exhausted cumulative CPU wall-clock budget')
    save_route('PASS')
    write_json(context.output/'mesh.json',record)
    return Artifact('TexturedCollisionAsset',context.output,source.allowed_uses)


def bind_textured_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    """Bind preserved MSH/texture and isolated collision parts through shared invariants."""
    from .mesh_nodes import _bind_mesh_impl
    return _bind_mesh_impl(parameters,inputs,context,visual_mode='textured_msh')


def import_textured_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    """Retain source visual arrays and derive one explicit metric +Z-up asset frame."""
    import numpy as np
    import trimesh
    _parameters(parameters)
    path=(context.base/parameters['source']).resolve()
    document=_document(path,parameters,context.use)
    adapter,msh,_=_helpers()
    raw=context.output/'raw'; raw.mkdir()
    for name,identity in document['files'].items():
        target=member(raw,name); target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(path.parent,name),target)
        if sha256(target)!=identity['sha256']:
            raise WorkflowError(f'Textured source changed while staging: {name}')
    source=member(raw,document['mesh'])
    source_visual=adapter.export_visual(source,context.output/'source-visual',document['files'][document['mesh']]['sha256'],
                                       compression_level=parameters.get('png_compression_level',6))
    # Raw adapter statements apply only to this untouched source-visual derivative.
    source_visual['source']='../raw/'+document['mesh']
    write_json(context.output/'source-visual'/'visual.json',source_visual)
    arrays=msh.read_msh(context.output/'source-visual'/'visual.msh')
    transform=np.asarray(parameters['T_asset_source'],dtype=float)
    rotation,translation=transform[:3,:3],transform[:3,3]
    scale=float(parameters['scale'])
    vertices=arrays['vert'].astype(float)@rotation.T*scale+translation
    normals=arrays['norm'].astype(float)@rotation.T
    msh.write_msh(context.output/'visual.msh',vertices,normals,arrays['uv'],arrays['face'])
    collision=adapter.collision_input(source,context.output/'collision-input.obj',scale,rotation)
    # collision_input shares baked scene coordinates and explicit rotation/scale;
    # translation is a separate derivative step, with raw OBJ geometry retained.
    collision_mesh=trimesh.load(context.output/'collision-input.obj',force='mesh',process=False)
    collision_mesh.vertices=np.asarray(collision_mesh.vertices)+translation
    collision_mesh.export(context.output/'collision-input.obj',include_texture=False)
    collision.update(translation_m=translation.tolist(),
                     collision_source_sha256=sha256(context.output/'collision-input.obj'))
    transformed=msh.read_msh(context.output/'visual.msh')
    record={'schema':'gen2sim_textured_mesh_asset_v1','source':document,
            'units':'m','frame':'asset local, +Z up','functional_axis':document['functional_axis'],
            'source_visual':'source-visual/visual.json','visual':'visual.msh',
            'base_color':'source-visual/base-color.png','collision_input':'collision-input.obj',
            'transform':{'scale':scale,'T_asset_source':transform.tolist(),
                         'order':'actual scene-node bake, uniform scale, proper rigid transform',
                         'functional_up_asset':(rotation@np.asarray(document['functional_axis']['up'])).tolist(),
                         'scale_provenance':document['scale_provenance']},
            'visual_derivative':{'raw_position_identity':'Preserved in source-visual/visual.msh',
                                 'vertices':len(transformed['vert']),'faces':len(transformed['face']),
                                 'visual_vertices_welded':0,'uv_and_face_indices_preserved':True,
                                 'position_quantization_max_m':float(np.abs(transformed['vert'].astype(float)-vertices).max()),
                                 'normals_rotation_only':True},
            'bounds':np.array([transformed['vert'].min(axis=0),transformed['vert'].max(axis=0)]).tolist(),
            'collision_derivative':collision,
            'acceptance':'Texture-preserving import and conditional collision input; convex decomposition and scene binding are separate consumers',
            'implementation':_identity(parameters,context.base)}
    from .asset_metadata import write_import_card
    write_import_card(record,context.output)
    write_json(context.output/'mesh.json',record)
    return Artifact('TexturedMeshAsset',context.output,tuple(document['allowed_uses']))


def texture_registry() -> dict[str, NodeType]:
    return {
        'import_textured_mesh':NodeType({},'TexturedMeshAsset',import_textured_mesh,_parameters,_identity),
        'decompose_textured_mesh':NodeType({'mesh':'TexturedMeshAsset'},'TexturedCollisionAsset',decompose_textured_mesh,_coacd_parameters,_coacd_identity),
        'bind_textured_mesh':NodeType({'bundle':'SceneBundle','asset':'TexturedCollisionAsset'},'SceneBundle',bind_textured_mesh,_bind_parameters),
    }


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--coacd-worker':
    try:
        raise SystemExit(_coacd_worker())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
