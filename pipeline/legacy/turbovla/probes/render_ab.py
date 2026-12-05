#!/usr/bin/env python3
"""同一物理状态，两种渲染，同一策略：它伸向哪个物体？

t0 的症状是策略搬错对象（cream_cheese 位移 0.51 m，目标 alphabet_soup 只有
0.03 m），而语言指令是正确的、CPU 上同一 checkpoint 有 70%。所以差异只可能在
**策略看到的图像**里。

这里把变量压到一个：取 MJWarp 的物理状态，写进 CPU MuJoCo，让两边渲染**同一个
状态**，各自喂给策略，比较它输出的动作。动作差异只能来自渲染。

判据不是"动作数值差多少"（那必然有差），而是**末端朝哪个物体去**：把第一个动作
块积分成一段位移，看它更接近哪个物体的水平位置。
"""
import os, sys, json
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/rlinf_run"); sys.path.insert(0, "/root/openvla-oft/scripts")

import numpy as np, torch, mujoco
from omegaconf import OmegaConf
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import mjwarp_libero_env as mjwarp_env
import rlinf_turbovla_policy as tvp

SUITE, TASK = "libero_10", int(os.environ.get("AB_TASK", "0"))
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
    "total_num_envs": 1, "max_episode_steps": 528, "max_steps_per_rollout_epoch": 528,
    "auto_reset": False, "ignore_terminations": False, "seed": 20260824,
    "group_size": 1, "is_eval": True, "physics_solver": "cg",
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "settle_steps": int(os.environ.get("AB_SETTLE", "0")),
    "init_params": {"camera_heights": 256, "camera_widths": 256},
})
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
obs = env.reset(randomize=False)
obs = obs[0] if isinstance(obs, tuple) else obs
sub = env.subs[0]
print("[ab] language:", sub.language, flush=True)

# 物体水平位置，用来判断动作朝谁
xpos = sub.env._d.xpos.numpy()
if xpos.ndim == 3: xpos = xpos[0]
mjm = sub.env.mjm
objs = {}
for b in range(mjm.nbody):
    a = mjm.body_jntadr[b]
    if a >= 0 and int(mjm.jnt_type[a]) == int(mujoco.mjtJoint.mjJNT_FREE):
        objs[mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b)] = xpos[b].copy()

# CPU 侧：同一 BDDL，写入 MJWarp 的当前 qpos/qvel，渲染同一状态
task = benchmark.get_benchmark_dict()[SUITE]().get_task(TASK)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
cpu = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
cpu.reset()
qpos = sub.env._d.qpos.numpy(); qvel = sub.env._d.qvel.numpy()
if qpos.ndim == 2: qpos, qvel = qpos[0], qvel[0]
d = cpu.env.sim.data._data
d.qpos[:] = qpos[:len(d.qpos)]; d.qvel[:] = qvel[:len(d.qvel)]
mujoco.mj_forward(cpu.env.sim.model._model, d)
cpu_obs = cpu.env._get_observations()

def act_of(main_img, wrist_img):
    o = {"main_images": torch.as_tensor(np.asarray(main_img)[None]),
         "wrist_images": torch.as_tensor(np.asarray(wrist_img)[None]),
         "states": obs["states"][:1],
         "task_descriptions": [sub.language],
         "training_task_slot": obs["training_task_slot"][:1]}
    with torch.no_grad():
        a, _ = policy.predict_action_batch(env_obs=o, do_sample=False,
                                           calculate_logprobs=False, calculate_values=False)
    return a.detach().cpu().float().numpy()[0]

mj_main = obs["main_images"][0]
mj_main = mj_main.detach().cpu().numpy() if hasattr(mj_main, "detach") else np.asarray(mj_main)
if mj_main.shape[0] in (1, 3): mj_main = np.transpose(mj_main, (1, 2, 0))
if mj_main.dtype != np.uint8: mj_main = (np.clip(mj_main, 0, 1) * 255).astype(np.uint8)
mj_wrist = obs["wrist_images"][0]
mj_wrist = mj_wrist.detach().cpu().numpy() if hasattr(mj_wrist, "detach") else np.asarray(mj_wrist)
if mj_wrist.shape[0] in (1, 3): mj_wrist = np.transpose(mj_wrist, (1, 2, 0))
if mj_wrist.dtype != np.uint8: mj_wrist = (np.clip(mj_wrist, 0, 1) * 255).astype(np.uint8)

cpu_main = np.asarray(cpu_obs["agentview_image"], dtype=np.uint8)
cpu_wrist = np.asarray(cpu_obs["robot0_eye_in_hand_image"], dtype=np.uint8)

# 朝向不能靠记忆假定。LIBERO 的 agentview 是上下翻的，MJWarp 侧还另有一层
# hflip，两个约定叠在一起很容易搞反 —— 而搞反的后果正是「动作差异」这个结论
# 本身，等于用带同一个 bug 的工具去验证。所以穷举四种翻转，取 MAE 最小的那个
# 作为对齐方式，并把 MAE 谱打出来：如果最小值和次小值差不多，说明朝向根本没
# 对上，这时任何动作差异都不可采信。
FLIPS = {"原样": lambda a: a, "上下": lambda a: a[::-1],
         "左右": lambda a: a[:, ::-1], "上下+左右": lambda a: a[::-1, ::-1]}
spectrum = {k: float(np.abs(mj_main.astype(float) - f(cpu_main).astype(float)).mean())
            for k, f in FLIPS.items()}
best = min(spectrum, key=spectrum.get)
ranked = sorted(spectrum.items(), key=lambda kv: kv[1])
print("[ab] 朝向 MAE 谱（越小越对齐）:", flush=True)
for k, v in ranked:
    print("     %-10s %.2f%s" % (k, v, "   ← 采用" if k == best else ""), flush=True)
sep = ranked[1][1] - ranked[0][1]
print("[ab] 最优与次优的间距 %.2f （间距小 = 朝向没对上，动作差异不可采信）" % sep, flush=True)

cpu_main_a = np.ascontiguousarray(FLIPS[best](cpu_main))
cpu_wrist_a = np.ascontiguousarray(FLIPS[best](cpu_wrist))

a_mj = act_of(mj_main, mj_wrist)
a_cpu = act_of(cpu_main_a, cpu_wrist_a)

try:
    import imageio.v2 as imageio
    for nm, im in [("mj_main", mj_main), ("cpu_main", cpu_main_a),
                   ("mj_wrist", mj_wrist), ("cpu_wrist", cpu_wrist_a)]:
        imageio.imwrite("/root/rlinf_run/ab_t%d_%s.png" % (TASK, nm), im)
    print("[ab] 图像已存 /root/rlinf_run/ab_t%d_*.png" % TASK, flush=True)
except Exception as exc:
    print("[ab] 存图失败:", exc, flush=True)

print("[ab] 对齐后图像 MAE: %.2f" % spectrum[best], flush=True)
print("[ab] 第一个动作块的平移分量累计:", flush=True)
print("     MJWarp: dx=%+.4f dy=%+.4f dz=%+.4f  夹爪均值 %+.3f"
      % (*a_mj[:, :3].sum(axis=0), a_mj[:, 6].mean()), flush=True)
print("     CPU   : dx=%+.4f dy=%+.4f dz=%+.4f  夹爪均值 %+.3f"
      % (*a_cpu[:, :3].sum(axis=0), a_cpu[:, 6].mean()), flush=True)
print("     逐元素最大差 %.4f" % np.abs(a_mj - a_cpu).max(), flush=True)
print("[ab] 场景物体水平位置:", flush=True)
for k, v in sorted(objs.items()):
    print("     %-28s x=%+.3f y=%+.3f z=%+.3f" % (k, *v), flush=True)
