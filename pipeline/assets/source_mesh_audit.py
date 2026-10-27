"""Read-only mesh representation audit; exact-position diagnostics preserve visual source bytes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import trimesh


def file_sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def glb_structure(path: Path) -> dict:
    """Inspect source JSON declarations without treating decoded/default normals as stored data."""
    with path.open('rb') as stream:
        head=stream.read(20)
        if len(head)!=20:raise ValueError('TruncatedGLB')
        magic,version,total,length,kind=struct.unpack('<4sIIII',head)
        if magic!=b'glTF' or version!=2 or total!=path.stat().st_size or kind!=0x4E4F534A:
            raise ValueError('UnsupportedGLBHeader')
        data=json.loads(stream.read(length))
    primitives=[p for mesh in data.get('meshes',[]) for p in mesh.get('primitives',[])]
    materials=data.get('materials',[])
    return {'mesh_declarations':len(data.get('meshes',[])),'primitives':len(primitives),
            'attributes':[sorted(p.get('attributes',{})) for p in primitives],
            'normal_primitives':sum('NORMAL' in p.get('attributes',{}) for p in primitives),
            'uv_primitives':sum('TEXCOORD_0' in p.get('attributes',{}) for p in primitives),
            'materials':len(materials),'images':len(data.get('images',[])),
            'base_colour_textured_materials':sum('baseColorTexture' in m.get('pbrMetallicRoughness',{}) for m in materials),
            'geometry_compression':data.get('extensionsUsed',[])}


def load_geometry(path: Path) -> tuple[np.ndarray,np.ndarray,int]:
    scene=trimesh.load(path,force='scene',process=False,skip_materials=True)
    parts=[]
    for node in scene.graph.nodes_geometry:
        transform,name=scene.graph[node]
        mesh=scene.geometry[name].copy();mesh.apply_transform(transform);parts.append(mesh)
    if not parts:raise ValueError('EmptySourceMesh')
    mesh=trimesh.util.concatenate(parts)
    return np.asarray(mesh.vertices),np.asarray(mesh.faces),len(parts)


def topology(vertices: np.ndarray,faces: np.ndarray) -> dict:
    vertices=np.asarray(vertices);faces=np.asarray(faces,dtype=np.int64)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3
            or not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or faces.min()<0 or faces.max()>=len(vertices)):
        raise ValueError('FiniteTriangleMeshRequired')
    # Packed edge keys avoid an expensive row-wise axis=0 sort on million-face sources.
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    first=np.minimum(edges[:,0],edges[:,1]);second=np.maximum(edges[:,0],edges[:,1])
    stride=int(len(vertices))
    if stride*stride>=np.iinfo(np.int64).max:raise ValueError('MeshIndexBudgetExceeded')
    keys=first*stride+second
    unique,counts=np.unique(keys,return_counts=True)
    used=int(np.unique(faces).size)
    return {'vertices':len(vertices),'used_vertices':used,'faces':len(faces),'edges':len(unique),
            'boundary_edges':int(np.count_nonzero(counts==1)),
            'nonmanifold_edges':int(np.count_nonzero(counts>2)),
            'two_face_edges':int(np.count_nonzero(counts==2)),
            'closed_edge_incidence':bool(np.all(counts==2)),
            'euler_used_vertices':used-len(unique)+len(faces),
            'index_degenerate_faces':int(np.count_nonzero((faces[:,0]==faces[:,1])|(faces[:,0]==faces[:,2])|(faces[:,1]==faces[:,2])))}


def exact_position_diagnostic(vertices: np.ndarray,faces: np.ndarray) -> dict:
    unique,inverse=np.unique(vertices,axis=0,return_inverse=True)
    recovered=unique[inverse]
    if not np.array_equal(recovered,vertices):raise AssertionError('ExactPositionMappingChangedCoordinates')
    welded=inverse[np.asarray(faces)]
    return {'method':'exact equal-position index quotient; diagnostic only; visual source immutable',
            'vertices_removed':len(vertices)-len(unique),'coordinates_preserved':True,
            'triangle_count_preserved':len(welded)==len(faces),'topology':topology(unique,welded)}


def inspect_mesh(path: Path,expected_sha256: str | None=None) -> dict:
    before=file_sha256(path)
    if expected_sha256 is not None and before!=expected_sha256:raise ValueError('SourceIdentityChanged')
    vertices,faces,instances=load_geometry(path)
    report={'source':str(path),'bytes':path.stat().st_size,'sha256':before,'instances':instances,
            'trimesh_version':trimesh.__version__,'source_topology':topology(vertices,faces),
            'exact_position':exact_position_diagnostic(vertices,faces),
            'bounds_source_units':[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()],
            'metric_units':'undeclared source units; no physical-volume or metric-error inference'}
    if path.suffix.lower()=='.glb':report['container']=glb_structure(path)
    else:
        normals=uv=0
        with path.open('r',encoding='utf-8',errors='replace') as stream:
            for line in stream:
                normals+=line.startswith('vn ');uv+=line.startswith('vt ')
        report['container']={'format':'OBJ','declared_normal_rows':normals,'declared_uv_rows':uv}
    if file_sha256(path)!=before:raise AssertionError('SourceBytesChangedDuringReadOnlyAudit')
    return report
