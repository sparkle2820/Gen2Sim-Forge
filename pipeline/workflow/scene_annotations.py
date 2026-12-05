"""Synchronous target-only annotations for native and mixed-Gaussian cameras."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import numpy as np

from .engine import WorkflowError,member,read_json,write_json


def visible_bbox(mask: np.ndarray):
    rows,cols=np.nonzero(mask)
    if not len(rows):return None
    return [int(cols.min()),int(rows.min()),int(cols.max()+1),int(rows.max()+1)]


def asset_pose(T_world_body: np.ndarray,binding: dict | None) -> tuple[np.ndarray,float]:
    result=np.asarray(T_world_body,dtype=float).copy()
    if binding is None:return result,1.
    rotation=np.asarray(binding['R_body_asset'],dtype=float)
    result[:3,:3]=T_world_body[:3,:3]@rotation
    result[:3,3]=T_world_body[:3,:3]@np.asarray(binding['translation_body_m'])+T_world_body[:3,3]
    return result,float(binding['fit_scale'])


def camera_record(model,data,name: str) -> dict:
    import mujoco
    cid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,name)
    if cid<0:raise WorkflowError('Annotation camera is absent: '+name)
    T=np.eye(4);T[:3,:3]=data.cam_xmat[cid].reshape(3,3);T[:3,3]=data.cam_xpos[cid]
    focal=128/np.tan(np.deg2rad(float(model.cam_fovy[cid]))/2)
    return {'name':name,'width':256,'height':256,'K_top_left':[[float(focal),0.,128.],[0.,float(focal),128.],[0.,0.,1.]],
        'T_world_camera_opengl':T.tolist(),'camera_axes':'+X right, +Y up, -Z forward',
        'near_m':float(model.vis.map.znear*model.stat.extent),'far_m':float(model.vis.map.zfar*model.stat.extent),
        'raster':'top-left HWC; pixel-corner coordinates, centres i+0.5'}


def project_world(points: np.ndarray,camera: dict) -> tuple[np.ndarray,np.ndarray]:
    T=np.asarray(camera['T_world_camera_opengl']);p=(np.asarray(points)-T[:3,3])@T[:3,:3]
    cv=p*np.array([1.,-1.,-1.]);K=np.asarray(camera['K_top_left']);z=cv[:,2]
    uv=(cv@K.T)[:,:2]/z[:,None]
    return uv,z


def appearance_labels(alpha: np.ndarray,visible: np.ndarray,threshold: float) -> tuple[np.ndarray,np.ndarray]:
    soft=np.asarray(alpha,dtype=np.float32)*np.asarray(visible,dtype=bool)
    instance=np.zeros(soft.shape,np.int16);instance[(soft>0)&(soft<threshold)]=-1
    instance[soft>=threshold]=1
    return instance,soft


def binding_category(root: Path,document: dict,binding: dict | None,nominal_label: str) -> dict:
    """Read only the selected object's card; native objects retain benchmark labels."""
    category={'label':nominal_label,'source_kind':'benchmark_nominal_label'}
    if binding is None:return category
    filename=binding.get('asset_metadata')
    if filename is None:
        # Historical single-slot bundles had one top-level card, without a binding pointer.
        bindings=document.get('asset_bindings',[])
        if len(bindings)!=1 or bindings[0]!=binding:return category
        filename=document.get('asset_metadata','asset.metadata.json')
        path=member(root,filename)
        if not path.is_file():return category
    else:
        path=member(root,filename)
    card=read_json(path);label=card['semantics']['category']
    if label['status']!='unknown':
        category={'label':label['value'],'source_kind':label['source_kind'],'status':label['status']}
    return category


class SceneLabelCapture:
    """RGB and labels share an immutable current physics/camera sample."""
    def __init__(self,env,scene: str | Path,output: str | Path,backend: str,target_slot: str,alpha_threshold: float=.5):
        import mujoco
        self.env,self.root,self.output=env,Path(scene),Path(output)
        self.document=read_json(self.root/'bundle.json');self.backend=backend;self.threshold=alpha_threshold
        self.model=getattr(env.sim.model,'_model',env.sim.model);self.data=getattr(env.sim.data,'_data',env.sim.data)
        self.context=env.sim._render_context_offscreen;self.option=copy.deepcopy(self.context.vopt)
        self.renderer=mujoco.Renderer(self.model,height=256,width=256);self.checked={};self.records=[]
        self.mass=self.model.body_mass.copy();self.friction=self.model.geom_friction.copy()
        if target_slot not in env.env.objects_dict:raise WorkflowError('Annotation target slot is absent')
        obj=env.env.objects_dict[target_slot];self.target_slot=target_slot
        self.body=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,obj.root_body)
        if self.body<0:raise WorkflowError('Annotation target body is absent')
        descendants=set()
        for bid in range(self.model.nbody):
            current=bid
            while current:
                if current==self.body:descendants.add(bid);break
                current=int(self.model.body_parentid[current])
        self.geoms=np.flatnonzero(np.isin(self.model.geom_bodyid,list(descendants)))
        self.binding=next((b for b in self.document.get('asset_bindings',[])if b['slot']==target_slot),None)
        self.category=binding_category(self.root,self.document,self.binding,type(obj).__name__)
        self.gaussian=None
        if backend=='gaussian_mixed':
            if self.document.get('gaussian_appearance',{}).get('slot')!=target_slot:
                raise WorkflowError('Gaussian annotations require the bound appearance target')
            from .gaussian_observations import GaussianObservation
            diagnostic=self.output/'appearance-diagnostics';diagnostic.mkdir()
            self.gaussian=GaussianObservation(env,self.root,diagnostic,'annotation_capture',capture_layers=True)
        elif backend!='native_mujoco':raise WorkflowError('Unsupported annotation backend')
        self.context.gl_ctx.make_current()

    def _native_layers(self,camera: str):
        import mujoco
        self.renderer.update_scene(self.data,camera=camera,scene_option=self.option)
        rgb=self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:depth=self.renderer.render().copy()
        finally:self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data,camera=camera,scene_option=self.option)
            seg=self.renderer.render().copy()
        finally:self.renderer.disable_segmentation_rendering()
        mask=np.isin(seg[...,0],self.geoms)&(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
        return rgb,depth,mask

    def capture(self,camera: str,control: int,phase: str='pre_action') -> dict:
        from PIL import Image
        before={k:getattr(self.data,k).copy()for k in ['qpos','qvel','ctrl']};sim_time=float(self.data.time)
        try:
            geometry_rgb,geometry_depth,geometry_mask=self._native_layers(camera)
            if camera not in self.checked:
                self.context.gl_ctx.make_current()
                raw=np.asarray(self.env.sim.render(camera_name=camera,width=256,height=256,depth=False)).copy()
                delta=int(np.abs(geometry_rgb.astype(int)-raw[::-1].astype(int)).max())
                if delta:raise WorkflowError('Label RGB differs from the native camera: '+str(delta))
                self.checked[camera]=delta
            cam=camera_record(self.model,self.data,camera)
            valid_geometry=(geometry_depth>=cam['near_m'])&(geometry_depth<cam['far_m']*(1-1e-6))&np.isfinite(geometry_depth)
            arrays={'geometry_reference_mask':geometry_mask,'geometry_reference_depth_m':np.where(valid_geometry,geometry_depth,0).astype(np.float32)}
            if self.gaussian is None:
                rgb=geometry_rgb;instance=geometry_mask.astype(np.int16);soft=geometry_mask.astype(np.float32)
                depth=geometry_depth;valid=valid_geometry;depth_role='native_geometric_camera_z'
            else:
                raw=self.gaussian.render(camera,control);rgb=np.ascontiguousarray(raw[::-1]);layer=self.gaussian.layers[camera]
                if layer['control']!=control or layer['sim_time_s']!=sim_time:raise WorkflowError('Gaussian label layers are stale')
                np.testing.assert_array_equal(rgb,layer['rgb_top_left'])
                instance,soft=appearance_labels(layer['alpha'],layer['visible'],self.threshold)
                depth=np.where(layer['visible'],layer['gaussian_expected_depth_m'],layer['native_background_depth_m'])
                valid=(depth>=cam['near_m'])&(depth<cam['far_m']*(1-1e-6))&np.isfinite(depth)
                arrays.update(gaussian_expected_depth_m=layer['gaussian_expected_depth_m'],
                    native_background_depth_m=layer['native_background_depth_m'],gaussian_visibility=layer['visible'])
                depth_role='appearance_composite_native_background_and_Gaussian_expected_camera_z'
            mask=instance==1;arrays.update(instance_map=instance,semantic_map=instance.copy(),
                target_mask=mask,soft_target_mask=soft,depth_m=np.where(valid,depth,0).astype(np.float32),depth_valid=valid)
            B=np.eye(4);B[:3,:3]=self.data.xmat[self.body].reshape(3,3);B[:3,3]=self.data.xpos[self.body]
            A,scale=asset_pose(B,self.binding);C=np.asarray(cam['T_world_camera_opengl']);Tca=np.linalg.inv(C)@A
            prefix=f'{control:05d}-{camera}';folder=self.output/'frames';folder.mkdir(exist_ok=True)
            Image.fromarray(rgb).save(folder/(prefix+'.png'));np.savez_compressed(folder/(prefix+'-labels.npz'),**arrays)
            record={'id':prefix,'control':control,'phase':phase,'sim_time_s':sim_time,'camera':cam,
                'rgb':'frames/'+prefix+'.png','labels':'frames/'+prefix+'-labels.npz',
                'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
                'policy_raw_rgb_sha256':hashlib.sha256(np.ascontiguousarray(rgb[::-1]).tobytes()).hexdigest(),
                'policy_raw_conversion':'vertical flip from stored top-left; SDK preprocessing is separate',
                'instance_id':1,'category_id':1,'category':self.category,'target_slot':self.target_slot,
                'bbox_xyxy_visible':visible_bbox(mask),'bbox_convention':'zero-based array pixels; half-open xyxy',
                'visible_pixels':int(mask.sum()),'ignore_pixels':int((instance<0).sum()),
                'mask_role':'native_visible_geometry'if self.gaussian is None else'Gaussian_visibility_alpha_threshold',
                'alpha_threshold':self.threshold if self.gaussian is not None else None,'depth_role':depth_role,
                'T_world_body':B.tolist(),'T_world_asset':A.tolist(),'T_camera_opengl_asset':Tca.tolist(),
                'uniform_asset_scale':scale,'asset_pose_frame':'normalized asset local, +Z up'if self.binding else'original body local',
                'pose_source':'current cached MuJoCo render transforms; see states.npz, distinct from integrated qpos',
                'physics_state_unchanged':True,'pixel_alignment_initial_max_abs':self.checked[camera]}
            for key,value in before.items():np.testing.assert_array_equal(value,getattr(self.data,key))
            if sim_time!=float(self.data.time):raise WorkflowError('Annotation rendering changed physical time')
            self.records.append(record);return record
        finally:self.context.gl_ctx.make_current()

    def close(self):
        try:
            if self.gaussian is not None:self.gaussian.close()
            self.renderer.close()
            if not np.array_equal(self.mass,self.model.body_mass)or not np.array_equal(self.friction,self.model.geom_friction):
                raise WorkflowError('Annotation capture changed mass/friction')
        finally:self.context.gl_ctx.make_current()
