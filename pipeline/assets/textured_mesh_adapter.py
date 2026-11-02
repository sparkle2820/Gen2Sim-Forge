"""Seam-preserving MuJoCo visual derivatives and conditional collision preprocessing."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from libero_msh import write_msh, read_msh
from source_mesh_audit import topology

# Compression changes file size and encoding time, while decoded pixels stay exact.
PNG_COMPRESSION_LEVEL = 6

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_visual(source: Path) -> trimesh.Trimesh:
    scene=trimesh.load(source,force='scene',process=False)
    nodes=list(scene.graph.nodes_geometry)
    if len(nodes)!=1:raise ValueError('One visual instance required; separate multi-material parts explicitly')
    transform,name=scene.graph[nodes[0]]
    # Imported glTF normals live in trimesh's cache; its default copy discards them.
    mesh=scene.geometry[name].copy(include_cache=True);mesh.apply_transform(transform)
    uv=getattr(mesh.visual,'uv',None)
    if uv is None or np.asarray(uv).shape!=(len(mesh.vertices),2) or not np.isfinite(uv).all():
        raise ValueError('Finite per-vertex UV required; seam indices must remain distinct')
    if not np.isfinite(mesh.vertices).all():raise ValueError('Finite visual positions required')
    return mesh

def export_visual(source: Path, destination: Path, expected_sha: str, compression_level: int | None = None) -> dict:
    level = PNG_COMPRESSION_LEVEL if compression_level is None else compression_level
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError('PNG compression level must be an integer in0..9')
    if sha(source)!=expected_sha:raise ValueError('Source identity changed')
    if destination.exists():raise FileExistsError(destination)
    mesh=load_visual(source);material=mesh.visual.material
    texture=getattr(material,'image',None)
    if texture is None:texture=getattr(material,'baseColorTexture',None)
    if texture is None:raise ValueError('Base-color texture required')
    rgba=np.asarray(texture.convert('RGBA'))
    alpha_mode=getattr(material,'alphaMode',None) or 'OPAQUE'
    if alpha_mode not in ('OPAQUE',):
        raise ValueError(f'Active alpha mode {alpha_mode} requires a separate renderer contract')
    destination.mkdir(parents=True)
    # OPAQUE glTF materials ignore image alpha. Preserve the source RGBA image
    # separately and pass unchanged RGB to MuJoCo's explicitly opaque material.
    texture.convert('RGBA').save(destination/'source-base-color-rgba.png',compress_level=level)
    texture.convert('RGB').save(destination/'base-color.png',compress_level=level)
    assert np.array_equal(np.asarray(Image.open(destination/'base-color.png')),rgba[...,:3])
    uv=np.asarray(mesh.visual.uv).copy();uv_msh=uv.copy();uv_msh[:,1]=1.-uv_msh[:,1]
    write_msh(destination/'visual.msh',mesh.vertices,mesh.vertex_normals,uv_msh,mesh.faces)
    arrays=read_msh(destination/'visual.msh')
    assert np.array_equal(arrays['face'],mesh.faces)
    assert np.array_equal(arrays['vert'],np.asarray(mesh.vertices,dtype=np.float32))
    assert np.array_equal(arrays['uv'],uv_msh.astype(np.float32))
    # Preserve auxiliary PBR maps, while declaring the native MuJoCo base-color rendering scope.
    maps={}
    for field in ['normalTexture','metallicRoughnessTexture','occlusionTexture','emissiveTexture']:
        image=getattr(material,field,None)
        if isinstance(image,Image.Image):
            filename=field+'.png';image.save(destination/filename,compress_level=level);maps[field]={'file':filename,'sha256':sha(destination/filename)}
    factors={field:np.asarray(getattr(material,field)).tolist() for field in ['baseColorFactor','metallicFactor','roughnessFactor','emissiveFactor'] if getattr(material,field,None) is not None}
    record={'schema':'gen2sim_textured_visual_v1','source':str(source),'source_sha256':expected_sha,
            'vertices':len(mesh.vertices),'faces':len(mesh.faces),'visual_vertices_welded':0,
            'png_compression_level':level,
            'mesh':'visual.msh','base_color':'base-color.png','auxiliary_maps':maps,'material_factors':factors,
            'texture_rgb_pixels_preserved':True,'triangle_coordinates_preserved_to_float32':True,
            'source_alpha_mode':alpha_mode,'source_nonopaque_alpha_fraction':float((rgba[...,3]!=255).mean()),
            'native_alpha_semantics':'opaque as declared by source material; original RGBA retained',
            'position_quantization_max_source_units':float(np.abs(arrays['vert'].astype(float)-mesh.vertices).max()),
            'uv_convention':'msh v=1-v_obj; per-corner association preserved through seam vertices',
            'native_render_scope':'base-color with explicit MuJoCo material; auxiliary PBR maps retained as source data',
            'source_units':'undeclared; metric placement requires an explicit task-slot transform'}
    assert sha(source)==expected_sha
    (destination/'visual.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8',newline='\n')
    return record

def collision_input(source: Path, destination: Path, scale: float, rotation: np.ndarray) -> dict:
    """Derive separate metric geometry; choose internal CoACD repair from observed defects."""
    rotation=np.asarray(rotation,dtype=float)
    if not np.isfinite(scale) or scale<=0:raise ValueError('Positive finite metric scale required')
    if (rotation.shape!=(3,3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=1e-10)
            or not np.isclose(np.linalg.det(rotation),1,rtol=0,atol=1e-10)):
        raise ValueError('Proper rigid rotation required')
    mesh=load_visual(source)
    original=sha(source)
    vertices=np.asarray(mesh.vertices)@np.asarray(rotation).T*scale
    unique,inverse=np.unique(vertices,axis=0,return_inverse=True)
    faces=inverse[mesh.faces]
    before=topology(unique,faces)
    keep=(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,0]!=faces[:,2])
    faces=faces[keep]
    result=trimesh.Trimesh(unique,faces,process=False)
    result.remove_unreferenced_vertices()
    after=topology(result.vertices,result.faces)
    admissible=after['closed_edge_incidence'] and result.is_winding_consistent and result.volume>0
    mode='off' if admissible else 'on'
    result.export(destination,include_texture=False)
    assert sha(source)==original
    return {'source_sha256':original,'scale':scale,'rotation':np.asarray(rotation).tolist(),'units':'m',
            'physical_scale_provenance':'explicit controlled task-size prior, not inferred real size',
            'before':before,'after_exact_degenerate_removal':after,'removed_index_degenerate_faces':int((~keep).sum()),
            'preprocess_mode':mode,'closed_oriented_positive_volume':bool(admissible),'collision_source_sha256':sha(destination)}
