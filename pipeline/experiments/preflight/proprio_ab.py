#!/usr/bin/env python3
"""评测喂给策略的 8 维本体感受，和训练语料记录的，是不是同一个量？

策略吃两样东西：图像和 state。图像那一维已由 swap_render_probe 单独隔离，这里
隔离另一维。两条路的构造并不相同：

    训练语料 (build_mjwarp_demo_dataset)
        位置 = obs_cpu["robot0_eef_pos"]
        姿态 = quat2axisangle(obs_cpu["robot0_eef_quat"])      # xyzw，robosuite
    评测   (warp_flow_observation.proprio)
        位置 = _d.site_xpos[eef_site_id]
        姿态 = _quat_wxyz_to_axis_angle(_d.xquat[orientation_body_id])   # wxyz，body

三处可能不等价：site 与 body 未必同一个坐标系；wxyz/xyzw 的转换函数是两个不同
的实现；以及 q 与 −q 表示同一旋转却给出**不同的轴角向量**（θ绕axis ↔ 2π−θ绕−axis），
而 `proprio` 的注释明说它刻意不做规范化——那条注释是为 flow checkpoint 写的，
TurboVLA 未必适用。

单个任务上对不上不足以定罪（整体偏差会平等地伤害所有任务，而实测各任务从 15%
到 95% 不等）。真正有判别力的是**逐任务的偏差谱**：如果 t0 的偏差远大于 t5/t9
这些高分任务，那就与成绩排序对上了。所以这里跑完 libero_10 全部十个任务。
"""
import os, sys, json
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
import _modpath; _modpath.setup_remote()

import numpy as np, torch, mujoco
from omegaconf import OmegaConf
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import mjwarp_libero_env as mjwarp_env

SUITE = os.environ.get("PA_SUITE", "libero_10")
TASK  = int(os.environ["PA_TASK"])

def quat2axisangle(q):
    """robosuite transform_utils.quat2axisangle，输入 (x,y,z,w)。"""
    q = np.asarray(q, dtype=np.float64)
    if q[3] > 1.0: q[3] = 1.0
    elif q[3] < -1.0: q[3] = -1.0
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0): return np.zeros(3)
    return (q[:3] * 2.0 * np.arccos(q[3])) / den

cfg = OmegaConf.create({
    "task_specs": [{"suite": SUITE, "task_id": TASK, "training_task_slot": 0}],
    "total_num_envs": 1, "max_episode_steps": 528, "max_steps_per_rollout_epoch": 528,
    "auto_reset": False, "ignore_terminations": False, "seed": 20260824,
    "group_size": 1, "is_eval": True, "physics_solver": "cg",
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "settle_steps": 0, "init_params": {"camera_heights": 64, "camera_widths": 64},
})
torch.cuda.set_device(0)
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
obs = env.reset(randomize=False)
obs = obs[0] if isinstance(obs, tuple) else obs
sub = env.subs[0]
mj_state = obs["states"][0].detach().cpu().numpy().astype(np.float64)

# 把同一物理状态写进 CPU robosuite env，按训练语料的方式取 proprio
task = benchmark.get_benchmark_dict()[SUITE]().get_task(TASK)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
ce = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
ce.reset()
qpos = sub.env._d.qpos.numpy(); qvel = sub.env._d.qvel.numpy()
if qpos.ndim == 2: qpos, qvel = qpos[0], qvel[0]
# ⚠ 写入必须断言生效。第一版直接改 `sim.data._data.qpos` 然后 mj_forward，
# 结果 CPU 侧的 proprio 在所有共用同一场景的任务上**完全相同** —— 写入根本没
# 进到 robosuite 读的那份 data 里，探针在拿「MJWarp 的当前状态」比「CPU 的默认
# 复位状态」。它不会报错，只会给出一个看似合理的偏差。
before = np.array(ce.env.sim.data.qpos[:], dtype=np.float64).copy()
n_q = min(len(ce.env.sim.data.qpos), len(qpos))
n_v = min(len(ce.env.sim.data.qvel), len(qvel))
ce.env.sim.data.qpos[:n_q] = qpos[:n_q]
ce.env.sim.data.qvel[:n_v] = qvel[:n_v]
ce.env.sim.forward()
after = np.array(ce.env.sim.data.qpos[:], dtype=np.float64)
write_err = float(np.abs(after[:n_q] - qpos[:n_q]).max())
if write_err > 1e-9:
    raise RuntimeError("qpos 写入未生效：最大残差 %.3e（nq_cpu=%d nq_mjwarp=%d）"
                       % (write_err, len(after), len(qpos)))
moved = float(np.abs(after[:n_q] - before[:n_q]).max())
o = ce.env._get_observations()

# 第二层陷阱：`_get_observations()` 可能返回缓存值。绕开它，直接从 sim data 读
# 同一个量；两者不一致就说明观测是陈的，上面那个断言保不住这一层。
_sm = ce.env.sim.model._model
_sd = ce.env.sim.data._data
_probe = {}
for _nm in ("gripper0_grip_site", "robot0_grip_site", "gripper0_eef", "robot0_eef"):
    _sid = mujoco.mj_name2id(_sm, mujoco.mjtObj.mjOBJ_SITE, _nm)
    if _sid >= 0:
        _probe[_nm] = [round(float(v), 5) for v in _sd.site_xpos[_sid]]
print("[probe] CPU 直读 site_xpos:", json.dumps(_probe), flush=True)
print("[probe] CPU 观测 robot0_eef_pos:", [round(float(v), 5) for v in o["robot0_eef_pos"]], flush=True)
print("[probe] CPU 手臂 qpos[:7]:", [round(float(v), 5) for v in ce.env.sim.data.qpos[:7]], flush=True)
print("[probe] MJWarp 手臂 qpos[:7]:", [round(float(v), 5) for v in qpos[:7]], flush=True)
_eid = getattr(sub.obs_builder, "eef_site_id", None)
print("[probe] MJWarp eef_site_id=%s  site 名=%s" % (
    _eid, mujoco.mj_id2name(sub.env.mjm, mujoco.mjtObj.mjOBJ_SITE, _eid) if _eid is not None else None), flush=True)
_ob = getattr(sub.obs_builder, "orientation_body_id", None)
print("[probe] MJWarp orientation_body_id=%s  body 名=%s" % (
    _ob, mujoco.mj_id2name(sub.env.mjm, mujoco.mjtObj.mjOBJ_BODY, _ob) if _ob is not None else None), flush=True)
cpu_state = np.concatenate((
    np.asarray(o["robot0_eef_pos"], dtype=np.float64),
    quat2axisangle(o["robot0_eef_quat"]),
    np.asarray(o["robot0_gripper_qpos"], dtype=np.float64),
))

pos_err = float(np.abs(mj_state[:3] - cpu_state[:3]).max())
rot_err = float(np.abs(mj_state[3:6] - cpu_state[3:6]).max())
grip_err = float(np.abs(mj_state[6:8] - cpu_state[6:8]).max())
# 符号翻转的判别式：若把 CPU 侧轴角取反后反而更接近，就是 q/−q 的分支差异
rot_err_flipped = float(np.abs(mj_state[3:6] + cpu_state[3:6]).max())

rec = {"suite": SUITE, "task": TASK, "nq_cpu": int(len(after)), "nq_mjwarp": int(len(qpos)),
       "write_moved_qpos_by": round(moved, 5), "mj": [round(float(v),5) for v in mj_state],
       "cpu": [round(float(v),5) for v in cpu_state],
       "pos_err": round(pos_err,5), "rot_err": round(rot_err,5),
       "rot_err_if_negated": round(rot_err_flipped,5), "grip_err": round(grip_err,5)}
print("[proprio] " + json.dumps(rec, ensure_ascii=False), flush=True)
