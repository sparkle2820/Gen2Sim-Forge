"""Explicit camera consumers own their image timing; proprioception stays enabled."""
import time

from .engine import WorkflowError


def validate_schedule(value):
    if value not in ('explicit','automatic'):
        raise WorkflowError('observation_schedule must be explicit or automatic')


def query_main_frame(image, recorded_stamp, current_stamp, render, *, reuse):
    """Own the RGB input from a video frame at the same control/time stamp."""
    if type(reuse) is not bool:
        raise WorkflowError('reuse_video_main must be boolean')
    if reuse and recorded_stamp == current_stamp:
        return image.copy(), True
    return render(), False


class ImageSchedule:
    def __init__(self,env,mode='explicit'):
        validate_schedule(mode)
        self.env,self.mode=env,mode
        self.original_render=env.sim.render
        self.calls=0;self.wall_s=0.
        self.images=[name for name,obs in env.env._observables.items()if obs.modality=='image'and obs.is_enabled()]
        if mode=='explicit':
            for name in self.images:env.env.modify_observable(name,'enabled',False)
        env.sim.render=self.render

    def render(self,*args,**kwargs):
        started=time.perf_counter()
        try:return self.original_render(*args,**kwargs)
        finally:self.calls+=1;self.wall_s+=time.perf_counter()-started

    def report(self):
        return {'mode':self.mode,'disabled_image_observables':self.images if self.mode=='explicit'else[],
            'legacy_render_calls':self.calls,'legacy_render_wall_s':self.wall_s,
            'counter_scope':'env.sim.render after initialization/wait; standalone Gaussian background/depth and CUDA calls use their own records',
            'input_contract':'Explicit pre-action dual-camera queries and one post-action video image per control'}

    def close(self):
        self.env.sim.render=self.original_render
        if self.mode=='explicit':
            for name in self.images:self.env.env.modify_observable(name,'enabled',True)
