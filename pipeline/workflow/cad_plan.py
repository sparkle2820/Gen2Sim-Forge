"""Bounded CAD/camera plan grammar shared by producer replay and live JSON outputs."""
import math
import re


def validate_camera(camera: dict) -> None:
    fields={'frames','fps','resolution','vertical_fov_degrees','radius_bbox_diagonals','schemes','holdout_seed','holdout_frames'}
    if not isinstance(camera,dict) or set(camera)!=fields:
        raise ValueError('CAMERA_FIELDS')
    for name,low,high in [('frames',8,48),('fps',1,60),('resolution',96,256),('holdout_seed',0,2**31-1),('holdout_frames',1,120)]:
        if type(camera[name]) is not int or not low<=camera[name]<=high:
            raise ValueError('CAMERA_RANGE')
    for name,low,high in [('vertical_fov_degrees',15,90),('radius_bbox_diagonals',1.,5.)]:
        if type(camera[name]) not in (int,float) or not math.isfinite(camera[name]) or not low<=camera[name]<=high:
            raise ValueError('CAMERA_RANGE')
    if camera['schemes']!=['arc90','orbit360','multi_elevation']:
        raise ValueError('CAMERA_SCHEMES')


def validate(plan: dict) -> dict:
    if not isinstance(plan, dict) or set(plan) != {'schema','planner','units','assets','camera','scope'}:
        raise ValueError('PLAN_SCHEMA')
    if plan['schema'] != 'cad_camera_plan_v1' or plan['units'] != 'm' or not 1 <= len(plan['assets']) <= 4:
        raise ValueError('PLAN_UNITS_OR_BUDGET')
    camera=plan['camera']
    validate_camera(camera)
    seen=set()
    for asset in plan['assets']:
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,48}',asset['id']) or asset['id'] in seen:
            raise ValueError('ASSET_IDENTIFIER')
        seen.add(asset['id'])
        common={'id','kind','color'}
        if asset['kind']=='handled_mug':
            fields={'radius','height','wall','handle_radius','handle_tube'}
            bounds={'radius':(.02,.07),'height':(.04,.16),'wall':(.002,.01),'handle_radius':(.015,.045),'handle_tube':(.003,.009)}
        elif asset['kind']=='slatted_basket':
            fields={'width','length','height','wall','slats'}
            bounds={'width':(.08,.24),'length':(.06,.2),'height':(.03,.12),'wall':(.003,.008),'slats':(3,8)}
            if type(asset['slats']) is not int:raise ValueError('SLAT_INTEGER')
        else:raise ValueError('ASSET_KIND')
        if set(asset)!=common|fields:raise ValueError('ASSET_FIELDS')
        for name,(low,high) in bounds.items():
            v=asset[name]
            if type(v) not in {int,float} or not math.isfinite(v) or not low<=v<=high:
                raise ValueError('ASSET_DIMENSION')
        if asset['kind']=='handled_mug' and asset['wall']>=asset['radius']/3:
            raise ValueError('MUG_WALL_GEOMETRY')
        if len(asset['color'])!=4 or any(type(v) not in {int,float} or not math.isfinite(v) or not 0<=v<=1 for v in asset['color']):
            raise ValueError('ASSET_COLOR')
    return plan

