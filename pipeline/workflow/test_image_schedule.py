from types import SimpleNamespace

import numpy as np
import pytest
from robosuite.utils.observables import Observable,sensor

from workflow.image_schedule import ImageSchedule
from workflow.engine import WorkflowError,write_json


def environment():
    count={'image':0,'proprio':0}
    pixels=np.ones((4,4,3),dtype=np.uint8)
    sim=SimpleNamespace(render=lambda:pixels.copy())
    @sensor(modality='image')
    def image(cache):
        count['image']+=1
        return sim.render()
    @sensor(modality='proprio')
    def proprio(cache):
        count['proprio']+=1
        return np.array([.1,.2,.3])
    observations={'camera':Observable('camera',image,sampling_rate=20),
        'proprio':Observable('proprio',proprio,sampling_rate=20),
        'disabled_camera':Observable('disabled_camera',image,enabled=False)}
    domain=SimpleNamespace(_observables=observations)
    domain.modify_observable=lambda name,key,value:observations[name].set_enabled(value)
    count.update(image=0,proprio=0)
    return SimpleNamespace(sim=sim,env=domain),count,pixels


def test_explicit_schedule_suppresses_real_image_sensors_and_preserves_proprio_and_manual_capture():
    env,count,pixels=environment();original=env.sim.render
    schedule=ImageSchedule(env)
    for obs in env.env._observables.values():obs.update(.05,{},force=True)
    assert count=={'image':0,'proprio':1}
    np.testing.assert_array_equal(env.env._observables['proprio'].obs,[.1,.2,.3])
    np.testing.assert_array_equal(env.sim.render(),pixels)
    assert schedule.report()['legacy_render_calls']==1
    assert schedule.report()['disabled_image_observables']==['camera']
    schedule.close()
    assert env.sim.render is original and env.env._observables['camera'].is_enabled()
    assert not env.env._observables['disabled_camera'].is_enabled()


def test_automatic_ablation_preserves_sensors_and_counts_actual_legacy_calls():
    env,count,_=environment();schedule=ImageSchedule(env,'automatic')
    try:
        for obs in env.env._observables.values():obs.update(.05,{},force=True)
        assert count=={'image':1,'proprio':1}
        env.sim.render()
        assert schedule.report()['legacy_render_calls']==2
        assert schedule.report()['disabled_image_observables']==[]
    finally:schedule.close()


def test_unknown_schedule_is_rejected_at_runtime_profile_boundary(tmp_path):
    from workflow.consumer_nodes import runtime_profile
    p=tmp_path/'r.json';write_json(p,{'schema':'gen2sim_oft_runtime_v1','observation_schedule':'skip_video'})
    with pytest.raises(WorkflowError,match='explicit or automatic'):runtime_profile(p)


def test_same_stamp_reuse_owns_pixels_and_changed_stamp_or_reference_mode_renders():
    from workflow.image_schedule import query_main_frame
    pixels=np.arange(48,dtype=np.uint8).reshape(4,4,3);calls=[]
    def render():calls.append(1);return np.full_like(pixels,99)
    reused,hit=query_main_frame(pixels,(8,.9),(8,.9),render,reuse=True)
    assert hit and calls==[]
    np.testing.assert_array_equal(reused,pixels)
    assert not np.shares_memory(reused,pixels)
    reused[:]=0;assert pixels.sum()>0
    for stamp,enabled in [((9,.9),True),((8,1.0),True),((8,.9),False)]:
        image,hit=query_main_frame(pixels,(8,.9),stamp,render,reuse=enabled)
        assert not hit and np.all(image==99)
    assert len(calls)==3
    with pytest.raises(WorkflowError,match='boolean'):
        query_main_frame(pixels,(8,.9),(8,.9),render,reuse=1)
