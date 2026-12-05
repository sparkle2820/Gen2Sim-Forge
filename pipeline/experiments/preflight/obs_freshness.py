#!/usr/bin/env python3
"""写进 qpos 之后，robosuite 的 `_get_observations()` 给的是新图还是缓存？

已经量到本体感受那一路是**陈的**：写入把 qpos 移了 0.041，`sim.data.site_xpos`
立刻跟着变，而 `_get_observations()["robot0_eef_pos"]` 一动不动。图像是同一个
observable 体系里的另一个 key，所以必须单独确认——如果图像也是陈的，那么
「MJWarp 物理 + CPU 渲染」那条臂全程喂的是复位那一帧，它的 0/10 跟渲染无关。

判据不靠读源码，靠改状态看图像动不动：把一个物体挪 20 cm，图像若几乎不变就是
缓存。同时用 `sim.render()` 直读作为对照，它绕开 observable 层。
"""
import os
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np, mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

task = benchmark.get_benchmark_dict()["libero_10"]().get_task(0)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
e = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
e.reset()

def via_observations():
    return np.asarray(e.env._get_observations()["agentview_image"], dtype=np.float64)

def via_render():
    return np.asarray(e.env.sim.render(camera_name="agentview", width=256, height=256),
                      dtype=np.float64)

a_obs, a_ren = via_observations(), via_render()

# 找一个自由物体，把它抬高 20 cm —— 画面上必然可见
m = e.env.sim.model._model
free = [b for b in range(m.nbody)
        if m.body_jntadr[b] >= 0
        and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)]
b = free[0]
adr = m.jnt_qposadr[m.body_jntadr[b]]
name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
e.env.sim.data.qpos[adr + 2] += 0.20
e.env.sim.forward()

b_obs, b_ren = via_observations(), via_render()

print("把 %s 抬高 0.20 m 之后：" % name)
print("  _get_observations()  图像变化 MAE = %.4f" % np.abs(b_obs - a_obs).mean())
print("  sim.render()         图像变化 MAE = %.4f" % np.abs(b_ren - a_ren).mean())
print()
verdict = "缓存（陈图）" if np.abs(b_obs - a_obs).mean() < 0.01 else "新鲜"
print("裁定：_get_observations() 的图像是 %s" % verdict)
print("裁定：sim.render() 的图像是 %s"
      % ("缓存（陈图）" if np.abs(b_ren - a_ren).mean() < 0.01 else "新鲜"))
