"""Current-state Gaussian RGB in native task cameras, with unchanged physics."""
from pathlib import Path
import copy
import time
import numpy as np
from .engine import read_json,sha256,write_json
from .gaussian_worker import srgb_to_linear,linear_to_srgb


def composite_linear(native_rgb, native_depth, splat_rgb, splat_depth, alpha):
    """gsplat direct linear RGB is premultiplied; native RGB is sRGB, depths camera-z metres."""
    native_rgb=np.asarray(native_rgb);splat_rgb=np.asarray(splat_rgb);alpha=np.asarray(alpha)
    native_depth=np.asarray(native_depth);splat_depth=np.asarray(splat_depth)
    if native_rgb.shape!=splat_rgb.shape or native_rgb.shape!=(256,256,3)or native_rgb.dtype!=np.uint8 or splat_rgb.dtype!=np.uint8:
        raise ValueError('Mixed RGB requires matching256x256x3 uint8 arrays')
    if any(x.shape!=(256,256)for x in (native_depth,splat_depth,alpha)):
        raise ValueError('Depth/alpha must share the image plane')
    if not all(np.isfinite(x).all()for x in (splat_depth,alpha))or np.any((alpha<0)|(alpha>1)):
        raise ValueError('Finite Gaussian depth and alpha in0..1 required')
    z=np.where(native_depth>0,native_depth,np.inf)
    visible=(alpha>1e-5)&(splat_depth>0)&(splat_depth<z)
    weight=alpha*visible
    linear=srgb_to_linear(native_rgb.astype(float)/255)*(1-weight[...,None])+(splat_rgb.astype(float)/255)*visible[...,None]
    return np.rint(linear_to_srgb(linear)*255).astype(np.uint8),visible


class GaussianObservation:
    """Render a bound Gaussian asset or a static world room with native occlusions."""
    def __init__(self,env,scene,output,case_id,*,capture_layers=False,room=False):
        import mujoco
        import torch
        from .gaussian_nodes import helpers
        helpers()
        from gsplat_renderer import GsplatAppearanceRenderer,ensure_backend
        from appearance_manifest import AppearanceAssetManifest
        self.env,self.root,self.output,self.case_id=env,Path(scene),Path(output),case_id
        self.model=getattr(env.sim.model,'_model',env.sim.model)
        self.data=getattr(env.sim.data,'_data',env.sim.data)
        document=read_json(self.root/'bundle.json')
        self.room=room
        self.binding=document.get('room_gaussian' if room else 'gaussian_appearance')
        if not self.binding:raise ValueError('Gaussian observation requires its declared scene attachment')
        binding=self.binding
        if room:
            from importlib.metadata import version
            slot='static_room'
            renderer_version=version('gsplat')
            digest=sha256(self.root/'room-gaussian/source.json')
            self.body=None
            # Leave every MuJoCo geom visible for camera-z occlusion.
            self.visual=np.empty(0,dtype=int)
        else:
            slot=binding['slot']
            fit=read_json(self.root/'appearance/fit.json')
            renderer_version=fit['runtime']['versions']['gsplat']
            digest=sha256(self.root/'appearance/fit.json')
            self.body=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,binding['body'])
            mesh=next(b for b in document['asset_bindings']if b['slot']==slot)
            self.visual=np.array([mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,n)for n in mesh['visual_geoms']])
            if self.body<0 or not len(self.visual)or np.any(self.visual<0):raise ValueError('Gaussian binding is absent from the active model')
        self.slot=slot
        self.manifest=AppearanceAssetManifest(1,slot,'gaussian_splat',binding['artifact'],binding['artifact_sha256'],
          'bound_calibrated_gaussian',renderer_version,digest,'declared_scene_attachment',
          'project_owned_private_research','HOLD/private',binding['point_count'],0,'gsplat_npz_v2','m',tuple(map(tuple,np.eye(4))),
          'mujoco_opengl_c2w',digest,'PASS',(),digest)
        self.backend=ensure_backend();self.gaussian=GsplatAppearanceRenderer(lambda uri:self.root/uri)
        if room and binding.get('renderer')=='gs_playground':
            from .playground_renderer import PlaygroundRoomRenderer
            self.gaussian=PlaygroundRoomRenderer(self.root/binding['artifact'],binding['artifact_sha256'])
            self.backend={**self.backend,'observer':'GS-Playground BatchSplat','gaussian_renderer':self.gaussian.version}
        self.native_context=env.sim._render_context_offscreen
        self.option=copy.deepcopy(self.native_context.vopt)
        self.renderer=mujoco.Renderer(self.model,height=256,width=256)
        self.mass=self.model.body_mass.copy();self.friction=self.model.geom_friction.copy()
        self.records=[];self.checked=set();self.last={}
        self.capture_layers=capture_layers;self.layers={}
        self.native_context.gl_ctx.make_current()

    def render(self,camera,control):
        import mujoco
        import torch
        from PIL import Image
        from appearance_renderer import FrameStamp,PhysicsSnapshot,AppearanceInstancePose,CameraSpec
        torch.cuda.synchronize();started=time.perf_counter()
        qpos=self.data.qpos.copy();qvel=self.data.qvel.copy();sim_time=float(self.data.time)
        saved=self.model.geom_rgba[self.visual,3].copy()
        try:
            legacy=None;native=None
            if camera not in self.checked:
                self.native_context.gl_ctx.make_current()
                legacy=np.asarray(self.env.sim.render(camera_name=camera,width=256,height=256,depth=False)).copy()
                self.renderer.update_scene(self.data,camera=camera,scene_option=self.option)
                native=self.renderer.render().copy()
            self.model.geom_rgba[self.visual,3]=0
            self.renderer.update_scene(self.data,camera=camera,scene_option=self.option)
            background=self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            try:depth=self.renderer.render().copy()
            finally:self.renderer.disable_depth_rendering()
            self.model.geom_rgba[self.visual,3]=saved
            cid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_CAMERA,camera)
            T=np.eye(4);T[:3,:3]=self.data.cam_xmat[cid].reshape(3,3);T[:3,3]=self.data.cam_xpos[cid]
            B=np.eye(4)
            if self.body is not None:
                B[:3,:3]=self.data.xmat[self.body].reshape(3,3);B[:3,3]=self.data.xpos[self.body]
            stamp=FrameStamp(0,0,self.case_id,0,int(control),int(round(sim_time/self.model.opt.timestep)),sim_time,'post_physics_substep')
            pose=AppearanceInstancePose(self.slot,self.slot,tuple(map(tuple,B)))
            snapshot=PhysicsSnapshot(stamp,tuple(qpos),tuple(qvel),(pose,),(),0.,())
            spec=CameraSpec(stamp,'main'if camera=='agentview'else'wrist',camera,256,256,float(self.model.cam_fovy[cid]),
                float(self.model.vis.map.znear*self.model.stat.extent),float(self.model.vis.map.zfar*self.model.stat.extent),
                tuple(map(tuple,T)),'mujoco_opengl_c2w','top_left_hwc_uint8')
            splat=self.gaussian.render(snapshot,spec,self.manifest)
            image,visible=composite_linear(background,depth,splat.rgb,splat.depth_m,splat.alpha)
            if legacy is not None:
                delta=np.abs(native.astype(int)-legacy[::-1].astype(int))
                alignment={'max_abs':int(delta.max()),'mean_abs':float(delta.mean()),'conversion':'Standalone top-left -> vertical flip -> legacy bottom-left'}
                if alignment['max_abs']!=0:raise ValueError('Standalone/native policy camera pixels differ: '+str(alignment))
                Image.fromarray(native).save(self.output/f'{camera}-native-top-left.png')
                Image.fromarray(image).save(self.output/f'{camera}-gaussian-top-left.png')
                np.savez_compressed(self.output/f'{camera}-first-composition.npz',background=background,native_depth=depth,
                    gs_rgb=splat.rgb,gs_depth=splat.depth_m,alpha=splat.alpha,visible=visible,T_world_camera=T,T_world_body=B)
                self.checked.add(camera)
                write_json(self.output/f'{camera}-alignment.json',alignment)
            if not np.array_equal(qpos,self.data.qpos)or not np.array_equal(qvel,self.data.qvel)or sim_time!=float(self.data.time):
                raise ValueError('Rendering changed the physical state')
            torch.cuda.synchronize()
            record={'camera':camera,'control':control,'sim_time_s':sim_time,'T_world_camera':T.tolist(),'T_world_body':B.tolist(),
                'gaussian_visible_pixels':int(visible.sum()),'gaussian_occluded_pixels':int(((splat.alpha>1e-5)&~visible).sum()),
                'render_s':time.perf_counter()-started,'physical_state_unchanged':True}
            self.records.append(record);self.last[camera]=record
            if self.capture_layers:
                self.layers[camera]={'control':control,'sim_time_s':sim_time,'alpha':splat.alpha.copy(),
                    'gaussian_expected_depth_m':splat.depth_m.copy(),'native_background_depth_m':depth.copy(),
                    'visible':visible.copy(),'rgb_top_left':image.copy()}
            # Match the existing policy input orientation exactly; SDK rotation remains unchanged.
            return np.ascontiguousarray(image[::-1])
        finally:
            self.model.geom_rgba[self.visual,3]=saved
            self.native_context.gl_ctx.make_current()

    def close(self):
        unchanged=np.array_equal(self.mass,self.model.body_mass)and np.array_equal(self.friction,self.model.geom_friction)
        self.renderer.close();self.native_context.gl_ctx.make_current()
        write_json(self.output/'gaussian-observations.json',{'backend':'gaussian_room' if self.room else 'gaussian_mixed','asset_sha256':self.binding['artifact_sha256'],
            'records':self.records,'physics_properties_unchanged':bool(unchanged),'cuda_backend':self.backend,
            'scope':('Static room Gaussian, native geometry occludes by live camera-z' if self.room
                     else 'Bound asset Gaussian, native robot/background') + '; policy raw raster bottom-left'})
        if not unchanged:raise ValueError('Appearance changed physical properties')
