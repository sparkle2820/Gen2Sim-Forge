"""Compile a bounded CAD-style mesh/camera plan into native Blender evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import bpy
import bmesh
from mathutils import Vector

parser = argparse.ArgumentParser()
parser.add_argument('--spec', required=True)
parser.add_argument('--output', required=True)
mode=parser.add_mutually_exclusive_group()
mode.add_argument('--preview-only', action='store_true')
mode.add_argument('--asset-only', action='store_true')
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
spec_path = Path(args.spec).resolve()
spec = json.loads(spec_path.read_text())
out = Path(args.output).resolve()
out.mkdir(parents=True, exist_ok=True)
cam_spec = spec['camera']
assert spec['schema'] == 'cad_camera_plan_v1' and spec['units'] == 'm'
assert 1 <= len(spec['assets']) <= 4 and 8 <= cam_spec['frames'] <= 48
assert 96 <= cam_spec['resolution'] <= 256
assert cam_spec['schemes'] == ['arc90', 'orbit360', 'multi_elevation']
started = time.monotonic()
results = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def material(name, rgba):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    node = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    node.inputs['Base Color'].default_value = rgba
    node.inputs['Roughness'].default_value = .36
    return mat


def move_collection(obj, collection):
    for owner in list(obj.users_collection):
        owner.objects.unlink(obj)
    collection.objects.link(obj)


def cube(name, position, dimensions, mat, collection):
    bpy.ops.mesh.primitive_cube_add(size=1, location=position)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    move_collection(obj, collection)
    obj.data.materials.append(mat)
    return obj


def mug(asset, mat, collection):
    radius, height, wall = asset['radius'], asset['height'], asset['wall']
    assert .02 <= radius <= .07 and .04 <= height <= .16 and .002 <= wall < radius / 3
    # Closed revolved solid: outside wall, lip, inside wall, inside floor and underside.
    profile = [(0, 0), (radius, 0), (radius, height), (radius-wall, height), (radius-wall, wall), (0, wall)]
    count = 64
    verts = [(r*math.cos(2*math.pi*i/count), r*math.sin(2*math.pi*i/count), z)
             for r,z in profile for i in range(count)]
    faces = []
    for band in range(len(profile)):
        for i in range(count):
            j=(i+1)%count
            faces.append((band*count+i, band*count+j, ((band+1)%len(profile))*count+j, ((band+1)%len(profile))*count+i))
    mesh = bpy.data.meshes.new('handled_mug_profile')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('SM_MugBody', mesh)
    collection.objects.link(obj)
    bm = bmesh.new(); bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-8)
    bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=1e-9)
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if e.is_wire], context='EDGES')
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh); bm.free()
    obj.data.materials.append(mat)
    # A closed handle ring is a separate intersecting part, with its assembly status recorded.
    bpy.ops.mesh.primitive_torus_add(major_segments=48, minor_segments=12,
        location=(radius + asset['handle_radius']*.95, 0, height*.56), rotation=(math.pi/2,0,0),
        major_radius=asset['handle_radius'], minor_radius=asset['handle_tube'])
    handle=bpy.context.object; handle.name='SM_MugHandle';move_collection(handle,collection)
    handle.data.materials.append(material('MAT_Handle', [.85,.88,.92,1]))
    return [obj, handle]


def basket(asset, mat, collection):
    width,length,height,wall = (asset[k] for k in ['width','length','height','wall'])
    count=asset['slats']
    assert .08 <= width <= .24 and .06 <= length <= .2 and .03 <= height <= .12 and 3 <= count <= 8
    objects=[cube('SM_BasketFloor',(0,0,wall/2),(width,length,wall),mat,collection)]
    for side in [-1,1]:
        for i in range(count):
            x=-width/2+(i+.5)*width/count
            objects.append(cube(f'SM_LongSlat_{side}_{i}',(x,side*(length-wall)/2,height/2),
                                (wall*1.5,wall,height),mat,collection))
        for i in range(count-1):
            y=-length/2+(i+.5)*length/(count-1)
            objects.append(cube(f'SM_EndSlat_{side}_{i}',(side*(width-wall)/2,y,height/2),
                                (wall,wall*1.5,height),mat,collection))
        objects.append(cube(f'SM_LongRim_{side}',(0,side*(length-wall)/2,height-wall/2),
                            (width,wall,wall),mat,collection))
        objects.append(cube(f'SM_EndRim_{side}',(side*(width-wall)/2,0,height-wall/2),
                            (wall,length,wall),mat,collection))
    return objects


def points_world(objects):
    return [o.matrix_world @ Vector(v) for o in objects for v in o.bound_box]


def fuse_components(objects, geo, scene):
    blockout=bpy.data.collections.new('COL_Blockout');scene.collection.children.link(blockout)
    operands=bpy.data.collections.new('COL_BooleanOperands');blockout.children.link(operands)
    result=objects[0].copy();result.data=objects[0].data.copy();result.name='SM_UnionedAsset';geo.objects.link(result)
    move_collection(objects[0],blockout)
    for obj in objects[1:]:move_collection(obj,operands)
    bpy.ops.object.select_all(action='DESELECT');result.select_set(True);bpy.context.view_layer.objects.active=result
    modifier=result.modifiers.new('FuseClosedComponents','BOOLEAN')
    modifier.operation='UNION';modifier.operand_type='COLLECTION';modifier.collection=operands;modifier.solver='EXACT'
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    blockout.hide_render=True;blockout.hide_viewport=True
    for obj in objects:obj.hide_render=True
    result.select_set(False)
    return [result]


def pose(camera, center, radius, polar, azimuth):
    p,a=math.radians(polar),math.radians(azimuth)
    eye=center+Vector((radius*math.sin(p)*math.cos(a),radius*math.sin(p)*math.sin(a),radius*math.cos(p)))
    camera.location=eye
    quaternion=(center-eye).to_track_quat('-Z','Y')
    if quaternion.dot(camera.rotation_quaternion) < 0:
        quaternion.negate()
    camera.rotation_quaternion=quaternion
    bpy.context.view_layer.update()


for asset in spec['assets']:
    directory=out/asset['id'];directory.mkdir(exist_ok=False)
    # This script runs only in a fresh factory-startup background Blender process.
    scene=bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj,do_unlink=True)
    geo=bpy.data.collections.new('COL_Geo_'+asset['id']);scene.collection.children.link(geo)
    cameras=bpy.data.collections.new('COL_Cameras_'+asset['id']);scene.collection.children.link(cameras)
    mat=material('MAT_Body_'+asset['id'],asset['color'])
    objects=mug(asset,mat,geo) if asset['kind']=='handled_mug' else basket(asset,mat,geo)
    objects=fuse_components(objects,geo,scene)
    for obj in objects:
        bpy.context.view_layer.objects.active=obj
        obj.select_set(True)
        for polygon in obj.data.polygons:polygon.use_smooth=False
        obj.select_set(False)
    bpy.context.view_layer.update()
    points=points_world(objects)
    lo=Vector(tuple(min(v[i] for v in points) for i in range(3)))
    hi=Vector(tuple(max(v[i] for v in points) for i in range(3)))
    center=(lo+hi)/2;diag=(hi-lo).length;radius=diag*cam_spec['radius_bbox_diagonals']
    scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=32
    scene.cycles.use_denoising=True
    scene.render.threads_mode='FIXED';scene.render.threads=4
    scene.render.resolution_x=scene.render.resolution_y=cam_spec['resolution'];scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA'
    scene.render.film_transparent=True;scene.render.fps=cam_spec['fps']
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    scene.view_settings.exposure=0;scene.view_settings.gamma=1
    world=bpy.data.worlds.new('World_'+asset['id']);world.use_nodes=True
    background=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')
    background.inputs[0].default_value=(.75,.75,.75,1);background.inputs[1].default_value=.8;scene.world=world
    light=bpy.data.lights.new('Key','AREA');light.energy=3;light.shape='DISK';light.size=.5
    light_obj=bpy.data.objects.new('Key',light);scene.collection.objects.link(light_obj)
    light_obj.location=center+Vector((.25,-.25,.35));light_obj.rotation_euler=(center-light_obj.location).to_track_quat('-Z','Y').to_euler()
    cam_data=bpy.data.cameras.new('CAM_Dataset');cam_data.type='PERSP';cam_data.sensor_fit='HORIZONTAL';cam_data.sensor_width=36
    cam_data.lens=18/math.tan(math.radians(cam_spec['vertical_fov_degrees']/2));cam_data.clip_start=.001;cam_data.clip_end=10
    camera=bpy.data.objects.new('CAM_Dataset',cam_data);cameras.objects.link(camera);scene.camera=camera
    camera.rotation_mode='QUATERNION'
    scene.frame_start=1;scene.frame_end=cam_spec['frames']
    focal=cam_spec['resolution']/(2*math.tan(math.radians(cam_spec['vertical_fov_degrees']/2)))
    K=[[focal,0,cam_spec['resolution']/2],[0,focal,cam_spec['resolution']/2],[0,0,1]]
    object_topology=[]
    for obj in objects:
        bm=bmesh.new();bm.from_mesh(obj.data)
        object_topology.append({'name':obj.name,'vertices':len(bm.verts),'faces':len(bm.faces),
            'boundary_edges':sum(e.is_boundary for e in bm.edges),'nonmanifold_edges':sum(not e.is_manifold for e in bm.edges)})
        assert not any(not e.is_manifold for e in bm.edges), (obj.name,'nonmanifold component')
        bm.free()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(directory/'asset.glb'),export_format='GLB',use_selection=True,export_animations=False)
    for obj in objects:obj.select_set(False)
    records=[]
    schemes=[] if args.asset_only else (cam_spec['schemes'][:1] if args.preview_only else cam_spec['schemes'])
    for scheme in schemes:
        (directory/scheme).mkdir()
        count=1 if args.preview_only else cam_spec['frames']
        for i in range(count):
            t=i/cam_spec['frames']
            polar=60.;azimuth=45.
            if scheme=='arc90':azimuth+=90*i/(cam_spec['frames']-1)
            elif scheme=='orbit360':azimuth+=360*t
            else:polar+=25*math.sin(2*math.pi*t);azimuth+=972*t
            scene.frame_set(i+1)
            pose(camera,center,radius,polar,azimuth)
            camera.keyframe_insert(data_path='location',frame=i+1)
            camera.keyframe_insert(data_path='rotation_quaternion',frame=i+1)
            path=directory/scheme/f'{i:03d}.png';scene.render.filepath=str(path)
            bpy.ops.render.render(write_still=True)
            records.append({'scheme':scheme,'index':i,'time_s':i/cam_spec['fps'],'polar_degrees':polar,'azimuth_degrees':azimuth,
                'T_world_camera':[[float(x) for x in row] for row in camera.matrix_world], 'K':K,
                'width':cam_spec['resolution'],'height':cam_spec['resolution'], 'path':path.relative_to(out).as_posix(),'sha256':sha(path)})
        # Each scene preserves one separately named action per sampling scheme.
        if camera.animation_data and camera.animation_data.action:
            action=camera.animation_data.action;action.name='AN_Camera_'+scheme
            track=camera.animation_data.nla_tracks.new();track.name='Camera_'+scheme
            strip=track.strips.new(action.name,1,action);track.mute=True
            camera.animation_data.action=None
    if camera.animation_data and camera.animation_data.nla_tracks:
        camera.animation_data.nla_tracks[-1].mute=False
    bpy.ops.wm.save_as_mainfile(filepath=str(directory/'scene.blend'))
    result={'asset':asset,'planner':spec['planner'],'kind':'CAD_STYLE_PROCEDURAL_REFERENCE', 'units':'m',
            'bbox_min':list(lo),'bbox_max':list(hi),'bbox_diagonal_m':diag,'orbit_radius_m':radius,
            'intrinsics':K,'camera_frame':'Blender/OpenGL c2w: local -Z forward, +Y up',
            'pixel_coordinates':'Top-left edge coordinates; pixel centers=(u+0.5,v+0.5)',
            'topology':object_topology,'assembly':'Exact Boolean union of closed mesh components; source blockout retained; mesh representation, not B-rep CAD',
            'asset_glb_sha256':sha(directory/'asset.glb'),'frames':records}
    dump(directory/'manifest.json',result);results.append(result)
    dump(out/'progress.json',{'assets_complete':len(results),'frames_complete':sum(len(r['frames']) for r in results)})
dump(out/'run-exit.json',{'exit':0,'seconds':time.monotonic()-started,'assets':len(results),'frames':sum(len(r['frames']) for r in results),
    'spec_sha256':sha(spec_path),'source_sha256':sha(__file__),'blender_version':bpy.app.version_string,'preview_only':args.preview_only,'asset_only':args.asset_only,
    'scope':spec['scope']})
