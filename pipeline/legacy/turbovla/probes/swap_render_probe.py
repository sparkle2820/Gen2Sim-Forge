#!/usr/bin/env python3
"""MJWarp 的物理，CPU 的眼睛 —— 把「渲染」这一维单独拔掉。

t0 的症状是策略搬错对象：语言指令要 alphabet soup 和 tomato sauce，机器人却
去动 cream cheese。同一个 checkpoint 在 CPU MuJoCo 上有 70%，在 MJWarp 上
0/4。差异只可能在两处：策略**看到**的图像，或者它**推动**的物理。

单帧对照（render_ab.py）显示同一状态下两种渲染让动作差 0.148，方向却一致 ——
不足以定罪。这里做能定罪的那个版本：物理全程由 MJWarp 推进，但每个控制步把
qpos/qvel 抄进一份 CPU MuJoCo 模型，由**它**渲染，图像喂给策略。

    A 臂  MJWarp 物理 + MJWarp 渲染   = 生产配置，已知约 15%
    B 臂  MJWarp 物理 + CPU 渲染      = 只换眼睛

B 回到 70% ⇒ 病因是渲染。B 仍是 15% ⇒ 渲染出局，病因在动力学。
两臂共用同一组初始状态、同一 checkpoint、同一 do_sample=False，所以差的只有
渲染器本身。
"""
import os, sys, json, time
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/rlinf_run"); sys.path.insert(0, "/root/openvla-oft/scripts")

import numpy as np, torch, mujoco
from omegaconf import OmegaConf
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import mjwarp_libero_env as mjwarp_env
import rlinf_turbovla_policy as tvp

SUITE  = os.environ.get("SW_SUITE", "libero_10")
TASK   = int(os.environ.get("SW_TASK", "0"))
ARM    = os.environ.get("SW_ARM", "cpu_render")     # cpu_render | mjwarp_render
WORLDS = int(os.environ.get("SW_WORLDS", "2"))
EPOCHS = int(os.environ.get("SW_EPOCHS", "5"))
STEPS  = int(os.environ.get("SW_STEPS", "528"))
SETTLE = int(os.environ.get("SW_SETTLE", "0"))
RES    = 256
CKPT = "/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_20260809/ckpt/turbovla_step_2200.pth"

model_cfg = OmegaConf.create({
    "model_type": "turbovla", "precision": "fp32",
    "ckpt_path": CKPT, "model_path": CKPT,
    "dinov3_path": "/root/turbovla_assets/weights/dinov3-vitb16-pretrain-lvd1689m",
    "bert_path": "/root/turbovla_assets/weights/bert-base-uncased",
    "action_dim": 7, "num_action_chunks": 12, "chunk_size": 12, "state_dim": 8,
    "policy_kind": "residual", "residual_scale": 0.3, "init_log_std": -2.0,
    "residual_hidden": 256, "residual_init_checkpoint": None,
    "twin_critic": True, "add_value_head": True, "state_dependent_std": False,
    "is_lora": False, "lora_path": None, "load_to_device": True,
    "value_type": "action_level", "image_transform": "mjwarp_hflip",
})
torch.cuda.set_device(0); torch.cuda.init()
policy = tvp.build_from_cfg(model_cfg, torch_dtype=torch.float32).cuda().eval()

cfg = OmegaConf.create({
    "task_specs": [{"suite": SUITE, "task_id": TASK, "training_task_slot": 0}],
    "total_num_envs": WORLDS, "max_episode_steps": STEPS,
    "max_steps_per_rollout_epoch": STEPS, "auto_reset": False,
    "ignore_terminations": False, "seed": 20260824, "group_size": 1,
    "is_eval": True, "physics_solver": "cg",
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "settle_steps": SETTLE,
    "init_params": {"camera_heights": RES, "camera_widths": RES},
})
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=WORLDS, seed_offset=0)
sub = env.subs[0]
LANG = sub.language
print("[swap] arm=%s task=%s/%d worlds=%d epochs=%d" % (ARM, SUITE, TASK, WORLDS, EPOCHS), flush=True)
print("[swap] language: %s" % LANG, flush=True)

# 每个 world 一份 CPU 渲染器；只用来看，不用来算物理。
cpu_envs = []
if ARM == "cpu_render":
    task = benchmark.get_benchmark_dict()[SUITE]().get_task(TASK)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    for _ in range(WORLDS):
        e = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
        e.reset(); cpu_envs.append(e)
    print("[swap] %d 个 CPU 渲染器就绪" % len(cpu_envs), flush=True)

def cpu_images():
    """把 MJWarp 当前状态抄进 CPU 模型并渲染。朝向由 render_ab 穷举定死：垂直翻转。"""
    qpos = sub.env._d.qpos.numpy(); qvel = sub.env._d.qvel.numpy()
    if qpos.ndim == 1: qpos = qpos[None]; qvel = qvel[None]
    mains, wrists = [], []
    for w, ce in enumerate(cpu_envs):
        nq = min(len(ce.env.sim.data.qpos), len(qpos[w]))
        nv = min(len(ce.env.sim.data.qvel), len(qvel[w]))
        ce.env.sim.data.qpos[:nq] = qpos[w][:nq]
        ce.env.sim.data.qvel[:nv] = qvel[w][:nv]
        ce.env.sim.forward()
        # ⚠ 绝不能用 `_get_observations()` 取图。实测：把一个物体抬高 0.20 m 后
        # 它返回的图像变化 MAE 恰好是 0.0000（`sim.render()` 是 0.5927）——
        # robosuite 的 observable 层按自己的采样率缓存，写进 qpos 不会让它失效。
        # 第一版探针就栽在这里：CPU 渲染臂 528 步全程喂的是复位那一帧，跑出
        # 0/10，看上去像「换了眼睛也没用」，实则根本没换成眼睛。
        mains.append(np.ascontiguousarray(
            np.asarray(ce.env.sim.render(camera_name="agentview", width=RES, height=RES),
                       dtype=np.uint8)[::-1]))
        wrists.append(np.ascontiguousarray(
            np.asarray(ce.env.sim.render(camera_name="robot0_eye_in_hand", width=RES, height=RES),
                       dtype=np.uint8)[::-1]))
    return torch.as_tensor(np.stack(mains)), torch.as_tensor(np.stack(wrists))

if ARM == "cpu_render":
    # 自检：CPU 渲染出来的图必须既不等于 MJWarp 的图（否则没换成），也必须随
    # 状态变化（否则是缓存）。两条都过了才开始记成绩。
    _o = env.reset(randomize=False)
    _o = _o[0] if isinstance(_o, tuple) else _o
    _m1, _ = cpu_images()
    _mj = _o["main_images"][0].detach().cpu().numpy().astype(np.float64)
    _c1 = _m1[0].numpy().astype(np.float64)
    if _mj.shape != _c1.shape:
        _mj = _mj.transpose(1, 2, 0) if _mj.shape[0] in (1, 3) else _mj
    zero = torch.zeros((WORLDS, 12, 7), dtype=torch.float32); zero[..., -1] = -1.0
    for _ in range(3):
        env.chunk_step(zero)
    _m2, _ = cpu_images()
    d_engine = float(np.abs(_mj - _c1).mean())
    d_time = float(np.abs(_m2[0].numpy().astype(np.float64) - _c1).mean())
    print("[swap] 自检 CPU图vsMJWarp图 MAE=%.3f（须>0，否则没换成眼睛）" % d_engine, flush=True)
    print("[swap] 自检 CPU图随时间 MAE=%.3f（须>0，否则是缓存陈图）" % d_time, flush=True)
    if d_time < 0.01:
        raise RuntimeError("CPU 渲染是陈图，探针无效")

results, t0 = [], time.time()
for ep in range(EPOCHS):
    obs = env.reset(randomize=False)
    obs = obs[0] if isinstance(obs, tuple) else obs
    done_steps = 0
    while done_steps < STEPS:
        if ARM == "cpu_render":
            m, w = cpu_images()
            obs = dict(obs); obs["main_images"] = m; obs["wrist_images"] = w
        with torch.no_grad():
            act, _ = policy.predict_action_batch(env_obs=obs, do_sample=False,
                                                 calculate_logprobs=False, calculate_values=False)
        out = env.chunk_step(act)
        obs_list = out[0]
        obs = obs_list[-1] if isinstance(obs_list, list) else obs_list
        done_steps += act.shape[1]
    succ = env._success_once.detach().cpu().numpy().astype(int).tolist()
    results += succ
    print("[swap] epoch %d/%d  worlds=%s  累计 %d/%d  (%.0fs)"
          % (ep + 1, EPOCHS, succ, sum(results), len(results), time.time() - t0), flush=True)

n, k = len(results), sum(results)
print("[swap] ARM=%s  %s/%d  成功 %d/%d = %.1f%%" % (ARM, SUITE, TASK, k, n, 100.0 * k / n), flush=True)
json.dump({"arm": ARM, "suite": SUITE, "task": TASK, "settle": SETTLE,
           "results": results, "n": n, "k": k, "rate": k / n, "language": LANG},
          open("/root/rlinf_run/swap_render_t%d_%s.json" % (TASK, ARM), "w"), indent=2)
