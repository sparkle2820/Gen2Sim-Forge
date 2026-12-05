"""Solid-colour mesh, CoACD and isolated task-slot nodes; dependencies load on use."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from .engine import Artifact, Context, NodeType, WorkflowError, member, read_json, sha256, write_json


def _fields(value: dict, names: set[str]) -> None:
    if set(value) != names:
        raise WorkflowError(f'Parameter fields must be {sorted(names)}')


def _mesh_parameters(value: dict) -> None:
    import numpy as np
    _fields(value, {'source','scale','T_asset_source'})
    if not isinstance(value['source'], str):
        raise WorkflowError('source must be a path string')
    if type(value['scale']) not in (int,float) or not 0 < value['scale'] < 1000:
        raise WorkflowError('scale must be a finite positive scalar below 1000')
    transform = np.asarray(value['T_asset_source'],dtype=float)
    if (transform.shape != (4,4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3],[0,0,0,1],atol=1e-10,rtol=0)
            or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-10,rtol=0)
            or not np.isclose(np.linalg.det(transform[:3,:3]),1,atol=1e-10,rtol=0)):
        raise WorkflowError('T_asset_source must be a proper rigid column-vector transform')


def _mesh_document(path: Path, use: str | None = None) -> dict:
    document = read_json(path)
    if (document.get('schema') != 'gen2sim_mesh_source_v1' or document.get('units') != 'm'
            or document.get('frame') != 'glTF scene, +Y up' or document.get('representation') != 'solid_colour_mesh'
            or not document.get('allowed_uses')):
        raise WorkflowError('Expected scoped metre glTF solid-colour mesh source')
    if use is not None and use not in document['allowed_uses']:
        raise WorkflowError(f'Source use is not admitted: {use}')
    mesh = member(path.parent,document['mesh'])
    identity = document['identity']
    if mesh.suffix.lower() != '.glb' or mesh.stat().st_size != identity['bytes'] or sha256(mesh) != identity['sha256']:
        raise WorkflowError('Raw mesh identity differs or format is not self-contained GLB')
    rgba = document['rgba']
    if not isinstance(rgba,list) or len(rgba) != 4 or any(type(x) not in (int,float) or not 0 <= x <= 1 for x in rgba):
        raise WorkflowError('rgba must contain four finite components in [0,1]')
    return document


def _mesh_identity(parameters: dict, base: Path) -> object:
    path = (base/parameters['source']).resolve()
    document = _mesh_document(path)
    return {'manifest':sha256(path),'mesh':document['identity']}


def import_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import numpy as np
    import trimesh
    path = (context.base/parameters['source']).resolve()
    document = _mesh_document(path,context.use)
    loaded = trimesh.load(member(path.parent,document['mesh']),force='scene',process=False)
    # Bake every glTF node transform; geometry.values() alone loses instancing and placement.
    parts = []
    for node in loaded.graph.nodes_geometry:
        transform, key = loaded.graph[node]
        part = loaded.geometry[key].copy()
        part.apply_transform(transform)
        parts.append(part)
    if not parts:
        raise WorkflowError('Mesh scene is empty')
    mesh = trimesh.util.concatenate(parts)
    raw_vertices = len(mesh.vertices)
    raw_bounds = mesh.bounds.copy()
    # This route explicitly carries solid colour; UV/normal seams share physical vertices.
    mesh.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=8)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise WorkflowError('Welded mesh must be a closed outward consistently wound solid')
    if not np.isfinite(mesh.vertices).all() or len(mesh.faces) > 200000:
        raise WorkflowError('Mesh is nonfinite or exceeds the 200000-face supported route')
    mesh.apply_scale(parameters['scale'])
    mesh.apply_transform(np.asarray(parameters['T_asset_source'],dtype=float))
    mesh.export(context.output/'visual.obj',file_type='obj',include_texture=False)
    shutil.copyfile(member(path.parent,document['mesh']),context.output/'raw.glb')
    record = {'schema':'gen2sim_mesh_asset_v1','source':document,
              'frame':'asset local, +Z up','units':'m','rgba':document['rgba'],
              'scale':parameters['scale'],'T_asset_source':parameters['T_asset_source'],
              'raw_vertices':raw_vertices,'welded_vertices':len(mesh.vertices),'faces':len(mesh.faces),
              'raw_bounds':raw_bounds.tolist(),'bounds':mesh.bounds.tolist(),
              'preprocessing':'solid-colour UV/normal seam welding at 8 decimal metre digits; rigid transform and explicit uniform scale',
              'runtime':{'trimesh':trimesh.__version__}}
    from .asset_metadata import write_import_card
    write_import_card(record,context.output)
    write_json(context.output/'mesh.json',record)
    return Artifact('MeshAsset',context.output,tuple(document['allowed_uses']))


def _coacd_parameters(value: dict) -> None:
    _fields(value,{'threshold','max_convex_hull','seed'})
    if type(value['threshold']) not in (int,float) or not 0.005 <= value['threshold'] <= 1:
        raise WorkflowError('Normalized CoACD threshold must be in [0.005,1]')
    if type(value['max_convex_hull']) is not int or not 1 <= value['max_convex_hull'] <= 64:
        raise WorkflowError('max_convex_hull must be an integer in 1..64')
    if type(value['seed']) is not int or value['seed'] < 0:
        raise WorkflowError('seed must be a nonnegative integer')


def _coacd_module():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import _modpath
    _modpath.setup()
    import coacd_asset_pipeline
    return coacd_asset_pipeline


def _coacd_identity(parameters: dict, base: Path) -> object:
    coacd_asset_pipeline = _coacd_module()
    return {'coacd':importlib.metadata.version('coacd'),'trimesh':importlib.metadata.version('trimesh'),
            'implementation':sha256(Path(coacd_asset_pipeline.__file__))}


def decompose_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    import coacd
    import numpy as np
    run_one = _coacd_module().run_one
    source = inputs['mesh']
    record = read_json(source.root/'mesh.json')
    shutil.copyfile(source.root/'visual.obj',context.output/'visual.obj')
    shutil.copyfile(source.root/'raw.glb',context.output/'raw.glb')
    # Reuse the repository's fail-closed convexity checks and numerical-repair bounds.
    options = dict(parameters,preprocess_mode='auto',preprocess_resolution=50,resolution=2000,
                   mcts_nodes=20,mcts_iterations=150,mcts_max_depth=3,pca=False,merge=True,
                   decimate=False,max_ch_vertex=256,extrude=False,extrude_margin=0.01,
                   apx_mode='ch',real_metric=False)
    # Native progress goes to stdout; keep the batch CLI's JSON result parseable.
    # Parameters, elapsed time, raw geometry and repairs remain in the asset manifest.
    coacd.set_log_level('error')
    result = run_one(source.root/'visual.obj',context.output/'collision',np.ones(3),options,
                     repair_numerical_convexity=True)
    record.update(schema='gen2sim_collision_asset_v1',coacd=result,
                  collision_runtime=_coacd_identity(parameters,context.base))
    from .asset_metadata import carry_card
    carry_card(source.root,context.output,record)
    write_json(context.output/'mesh.json',record)
    return Artifact('CollisionAsset',context.output,source.allowed_uses)


def _bind_parameters(value: dict) -> None:
    _fields(value,{'slot','body','fit','orientation','physical_properties'})
    if any(not isinstance(value[k],str) or not value[k] for k in ('slot','body')):
        raise WorkflowError('slot and body must be nonempty strings')
    if value['fit'] not in ('uniform_inside_original_visual_bounds_bottom_aligned',
                            'uniform_to_original_visual_height_bottom_aligned'):
        raise WorkflowError('Unsupported fit: explicit uniform bottom-aligned fit required')
    if value['orientation'] != 'world_upright_at_source_state':
        raise WorkflowError('Explicit source-state world-upright orientation required')
    if value['physical_properties'] != 'preserve_original_controlled_assumption':
        raise WorkflowError('Explicit original physical-property assumption required')


def _numbers(value) -> str:
    return ' '.join(format(float(x),'.17g') for x in value)


def _visual_points(model, body_id: int):
    import mujoco
    import numpy as np
    points=[]
    for index in np.flatnonzero(model.geom_bodyid == body_id):
        if int(model.geom_group[index]) != 1 or int(model.geom_type[index]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mesh_id=int(model.geom_dataid[index]); start=int(model.mesh_vertadr[mesh_id]); count=int(model.mesh_vertnum[mesh_id])
        rotation=np.empty(9); mujoco.mju_quat2Mat(rotation,model.geom_quat[index])
        points.append(model.mesh_vert[start:start+count]@rotation.reshape(3,3).T+model.geom_pos[index])
    if not points:
        raise WorkflowError('Task slot needs an existing mesh visual in geom group 1')
    return np.concatenate(points)


def _visual_bounds(model, body_id: int):
    import numpy as np
    points=_visual_points(model,body_id)
    return np.array([points.min(axis=0),points.max(axis=0)])


def _bind_mesh_impl(parameters: dict, inputs: dict[str, Artifact], context: Context,
                    *, visual_mode: str = 'solid_colour') -> Artifact:
    import mujoco
    import numpy as np
    import trimesh
    from .nodes import _bundle
    source, asset = inputs['bundle'], inputs['asset']
    document=_bundle(source,context.use)
    previous_bindings=document.get('asset_bindings',[])
    if any(b['slot']==parameters['slot'] or b['body']==parameters['body'] for b in previous_bindings):
        raise WorkflowError('Duplicate task slot or body binding')
    binding_index=len(previous_bindings)
    # Keep historical single-slot paths while making every subsequent asset independent.
    suffix=f'-{binding_index:03d}' if binding_index else ''
    asset_directory='bound-asset'+suffix
    source_directory='asset-source'+suffix
    metadata_path='asset.metadata'+suffix+'.json'
    if mujoco.__version__ != document['source_runtime']['mujoco']:
        raise WorkflowError('MuJoCo runtime version differs from the scene source')
    mesh_record=read_json(asset.root/'mesh.json')
    if visual_mode not in ('solid_colour','textured_msh'):
        raise WorkflowError(f'Unknown binding visual mode: {visual_mode}')
    if mesh_record.get('schema') != 'gen2sim_collision_asset_v1':
        raise WorkflowError('Collision asset schema differs from binding visual mode')
    if visual_mode == 'textured_msh':
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        import _modpath
        _modpath.setup()
        from libero_msh import read_msh, write_msh
    model=mujoco.MjModel.from_xml_path(str(member(source.root,document['mjcf'])))
    body_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,parameters['body'])
    if body_id < 0:
        raise WorkflowError('Requested task body is absent')
    tree=ET.parse(member(source.root,document['mjcf']))
    root=tree.getroot()
    bodies=[b for b in root.iter('body') if b.get('name')==parameters['body']]
    if len(bodies) != 1 or bodies[0].find('body') is not None:
        raise WorkflowError('Binding requires one rigid leaf body')
    body=bodies[0]
    geoms=body.findall('geom')
    contact=[g for g in geoms if int(g.get('group','0'))==0]
    if not contact or any(g.get('name') is None for g in geoms):
        raise WorkflowError('Slot needs named original visual/collision geometry')
    source_data=mujoco.MjData(model)
    with np.load(member(source.root,document['initial_state']),allow_pickle=False) as state:
        mujoco.mj_setState(model,source_data,state['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model,source_data)
    R_world_body=source_data.xmat[body_id].reshape(3,3).copy()
    # Fit in world-oriented coordinates about the body's origin, then bake into body local.
    # A benchmark body may be rotated90 degrees even when its original visual is upright.
    reference=_visual_points(model,body_id)@R_world_body.T
    bounds=np.array([reference.min(axis=0),reference.max(axis=0)])
    imported=np.asarray(mesh_record['bounds'])
    ratios=(bounds[1]-bounds[0])/(imported[1]-imported[0])
    scale=float(ratios[2] if parameters['fit']=='uniform_to_original_visual_height_bottom_aligned'
                else np.min(ratios))
    position=(bounds[0]+bounds[1])/2-scale*(imported[0]+imported[1])/2
    position[2]=bounds[0,2]-scale*imported[0,2]
    for name in document['files']:
        target=member(context.output,name); target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(member(source.root,name),target)
    directory=context.output/asset_directory
    if directory.exists() or (binding_index and (context.output/metadata_path).exists()):
        raise WorkflowError('Binding output namespace already exists')
    directory.mkdir()
    # Both representations receive the identical transform, baked once before MJCF compilation.
    if visual_mode == 'textured_msh':
        visual_path=asset.root/'visual.msh'
        if not visual_path.is_file() or not (asset.root/'base-color.png').is_file():
            raise WorkflowError('Textured collision asset needs visual.msh and base-color.png')
        mesh_paths=[('visual.msh',visual_path)]
    else:
        visual_path=asset.root/'visual.obj'
        mesh_paths=[('visual.obj',visual_path)]
    mesh_paths += [(f'part_{i:03d}.obj',asset.root/'collision'/p['file'])
                   for i,p in enumerate(mesh_record['coacd']['parts'])]
    for index,(name,path) in enumerate(mesh_paths):
        if visual_mode == 'textured_msh' and index == 0:
            arrays=read_msh(path)
            vertices=(arrays['vert'].astype(float)*scale+position)@R_world_body
            normals=arrays['norm'].astype(float)@R_world_body
            write_msh(directory/name,vertices,normals,arrays['uv'],arrays['face'])
            shutil.copyfile(asset.root/'base-color.png',directory/'base-color.png')
        else:
            mesh=trimesh.load(path,force='mesh',process=False)
            mesh.vertices=(np.asarray(mesh.vertices)*scale+position)@R_world_body
            mesh.export(directory/name,file_type='obj',include_texture=False)
    if visual_mode == 'textured_msh':
        # Keep source-frame visual/dependencies relocatable with the bound bundle;
        # the binding record still carries their original byte identities.
        for member_directory in ('raw','source-visual'):
            source_path=asset.root/member_directory
            if source_path.is_dir():
                shutil.copytree(source_path,context.output/source_directory/member_directory)
    for geom in geoms: body.remove(geom)
    for inertia in body.findall('inertial'): body.remove(inertia)
    ET.SubElement(body,'inertial',pos=_numbers(model.body_ipos[body_id]),
                  quat=_numbers(model.body_iquat[body_id]),mass=format(float(model.body_mass[body_id]),'.17g'),
                  diaginertia=_numbers(model.body_inertia[body_id]))
    assets=root.find('asset')
    if assets is None: assets=ET.SubElement(root,'asset')
    prefix=parameters['slot']+'_workflow_'
    generated_names={'mesh':{prefix+f'mesh{i}' for i in range(len(mesh_paths))},
                     'geom':{prefix+f'g{i}' for i in range(len(mesh_paths))}}
    if visual_mode == 'textured_msh':
        generated_names.update(texture={prefix+'base_color'},material={prefix+'material'})
    for tag,proposed in generated_names.items():
        if proposed.intersection(e.get('name') for e in root.iter(tag)):
            raise WorkflowError(f'Binding would collide with existing {tag} names')
    names=[]
    for index,(name,path) in enumerate(mesh_paths):
        mesh_name=prefix+f'mesh{index}'
        ET.SubElement(assets,'mesh',name=mesh_name,file=asset_directory+'/'+name)
        geom_name=prefix+f'g{index}'
        attrs={'name':geom_name,'type':'mesh','mesh':mesh_name,'density':'0'}
        if index==0:
            if visual_mode == 'textured_msh':
                texture_name=prefix+'base_color'
                material_name=prefix+'material'
                ET.SubElement(assets,'texture',name=texture_name,type='2d',file=asset_directory+'/base-color.png')
                ET.SubElement(assets,'material',name=material_name,texture=texture_name,texuniform='false',rgba='1 1 1 1')
                attrs.update(group='1',contype='0',conaffinity='0',material=material_name)
            else:
                attrs.update(group='1',contype='0',conaffinity='0',rgba=_numbers(mesh_record['rgba']))
        else:
            # Retain the original solver/friction choices; their truth is a declared control.
            for key in ('solimp','solref','friction','condim','contype','conaffinity','margin','gap','priority','solmix'):
                if key in contact[0].attrib: attrs[key]=contact[0].get(key)
            attrs.update(group='0',rgba='0.8 0.8 0.8 0.3')
            names.append(geom_name)
        ET.SubElement(body,'geom',attrs)
    tree.write(member(context.output,document['mjcf']),encoding='unicode')
    fitted=mujoco.MjModel.from_xml_path(str(member(context.output,document['mjcf'])))
    # Independent compiled-model comparisons catch compiler inertia/geometry side effects.
    differences={}
    for field in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat',
                  'jnt_type','jnt_qposadr','jnt_dofadr','actuator_ctrlrange','actuator_gainprm','actuator_biasprm',
                  'cam_pos','cam_quat','site_pos','site_quat','site_bodyid'):
        a,b=np.asarray(getattr(model,field)),np.asarray(getattr(fitted,field))
        if a.shape != b.shape: raise WorkflowError(f'Binding changed model structure: {field}')
        delta=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.
        differences[field]=delta
        if delta > 1e-12: raise WorkflowError(f'Binding changed preserved model property: {field} ({delta})')
    if (model.nq,model.nv,model.nu) != (fitted.nq,fitted.nv,fitted.nu):
        raise WorkflowError('Binding changed generalized state/action dimensions')
    # A later binding must retain every earlier slot's compiled contact/visual settings,
    # including any explicit collision routing already applied to the source bundle.
    old_geoms=np.flatnonzero(model.geom_bodyid != body_id)
    new_geoms=np.flatnonzero(fitted.geom_bodyid != body_id)
    if len(old_geoms)!=len(new_geoms):
        raise WorkflowError('Binding changed preserved scene geometry count')
    for old_id,new_id in zip(old_geoms,new_geoms):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(old_id))
        if name!=mujoco.mj_id2name(fitted,mujoco.mjtObj.mjOBJ_GEOM,int(new_id)):
            raise WorkflowError(f'Binding changed preserved scene geometry name: {name}')
        for field in ('geom_type','geom_bodyid','geom_group','geom_pos','geom_quat','geom_size',
                      'geom_friction','geom_solimp','geom_solref','geom_contype','geom_conaffinity',
                      'geom_condim','geom_margin','geom_gap','geom_priority','geom_solmix'):
            if not np.allclose(getattr(model,field)[old_id],getattr(fitted,field)[new_id],atol=1e-12,rtol=0):
                raise WorkflowError(f'Binding changed preserved geometry: {name} {field}')
    binding={'slot':parameters['slot'],'body':parameters['body'],'contact_geoms':names,
             'visual_geoms':[prefix+'g0'],'source_mesh':mesh_record['source'],
             'fit':parameters['fit'],
             'fit_scale_source':{'source_kind':'benchmark_task_prior',
                 'reference':'original_task_visual_geometry','units':'m',
                 'status':'controlled_assumption','real_object_size':'unknown',
                 'evidence':'original_visual_bounds'},
             'fit_scale':scale,'fit_translation_m':position.tolist(),'original_visual_bounds':bounds.tolist(),
             'fitted_visual_bounds':_visual_bounds(fitted,body_id).tolist(),
             'fit_frame':'World-oriented axes about the source-state body origin',
             'R_body_asset':R_world_body.T.tolist(),
             'translation_body_m':(position@R_world_body).tolist(),
             'asset_up_world':(R_world_body@R_world_body.T@np.array([0.,0.,1.])).tolist(),
             'physical_properties':'Original slot mass, inertia and friction retained as controlled assumptions; generated-object measurements require separate provenance.',
             'preserved_compiled_arrays':differences,'coacd_parts':len(names),
             'geometry_directory':asset_directory,
             'task_meaning':'Geometry intervention in the original semantic slot; task language and BDDL retain the original referent.',
             'success_implementation':'Original installed LIBERO predicate and target sites'}
    if visual_mode == 'textured_msh':
        binding['visual_mode']='textured_msh'
    source_visual='self-authored textured MSH visual with explicit base-colour texture' if visual_mode == 'textured_msh' else 'self-authored solid-colour CAD mesh in task slots'
    if previous_bindings:
        source_visual='Task-slot mesh interventions; each binding records its own source and representation'
    document=dict(document,source_kind='task_slot_mesh_intervention',visual=source_visual,
                  asset_bindings=previous_bindings+[binding],public_release='HOLD',
                  allowed_uses=[use for use in source.allowed_uses if use in asset.allowed_uses],
                  reference_images_role='Baseline source scene; variant observations reside in the actual consumer batch')
    if 'compiled_model_array_differences' in document:
        document['source_scene_compile_differences']=document.pop('compiled_model_array_differences')
    # Geometry changes contacts. Preserve generalized state but recompute acceleration/warmstart.
    state_path=member(context.output,document['initial_state'])
    data=mujoco.MjData(fitted)
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    with np.load(state_path,allow_pickle=False) as state:
        state_arrays={key:state[key] for key in state.files}
        mujoco.mj_setState(fitted,data,state_arrays['integration'],flag)
    data.qacc_warmstart[:]=0
    mujoco.mj_forward(fitted,data)
    integration=np.empty(mujoco.mj_stateSize(fitted,flag))
    mujoco.mj_getState(fitted,data,integration,flag)
    state_arrays.update(integration=integration,qacc=data.qacc,qpos=data.qpos)
    np.savez(state_path,**state_arrays)
    document['diagnostic_initial_state']='Source post-settle generalized state with variant-derived acceleration; LIBERO consumer independently settles the same bank entry'
    from .asset_metadata import write_bound_card,FILENAME
    write_bound_card(asset.root,context.output,mesh_record,binding,fitted,body_id,
                     metadata_path=metadata_path,binding_index=binding_index,
                     geometry_directory=asset_directory)
    if not previous_bindings:document['asset_metadata']=FILENAME
    write_json(directory/'geometry.json',mesh_record)
    document['files']={p.relative_to(context.output).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)}
                       for p in sorted(context.output.rglob('*')) if p.is_file() and p.name != 'bundle.json'}
    write_json(context.output/'bundle.json',document)
    return Artifact('SceneBundle',context.output,tuple(use for use in source.allowed_uses if use in asset.allowed_uses))


def bind_mesh(parameters: dict, inputs: dict[str, Artifact], context: Context) -> Artifact:
    return _bind_mesh_impl(parameters,inputs,context,visual_mode='solid_colour')


def mesh_registry() -> dict[str, NodeType]:
    return {
        'import_mesh':NodeType({},'MeshAsset',import_mesh,_mesh_parameters,_mesh_identity),
        'decompose_mesh':NodeType({'mesh':'MeshAsset'},'CollisionAsset',decompose_mesh,_coacd_parameters,_coacd_identity),
        'bind_mesh':NodeType({'bundle':'SceneBundle','asset':'CollisionAsset'},'SceneBundle',bind_mesh,_bind_parameters),
    }
