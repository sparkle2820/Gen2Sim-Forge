#!/usr/bin/env python3
"""场景在抖，抖多厉害，什么时候抖 —— 以及换回 MJCF 声明的求解器还抖不抖。

用户逐帧看 528 帧全帧率视频后报告：所有物体持续抖动；**一夹住物体就剧烈抖**；
t0 在第二次放入篮子约 2 秒后抖幅在 1 秒内急剧放大、所有物体飞出去；t7 抖到把
篮子都掀翻了。局部接触引发**全局**抖动，在 MuJoCo 里只有一条路径：所有接触在
同一个约束系统里求解，解不收敛就把残差喷给每个自由体。

已核实的配置事实：
  * LIBERO 的 MJCF 声明 solver=NEWTON, iterations=100, ls_iterations=50,
    cone=ELLIPTIC, impratio=20.0
  * 评测路径把 solver 强制改成 **CG**（`physics_solver: cg`），迭代数不变
  * mujoco_warp 3.10.0.2 **支持 NEWTON**（`docs/17` 假设 12 记的"MJWarp 只能
    CG"与装的版本不符）
  * `put_model` 传 impratio/cone/iterations，**不传 ls_iterations**

`docs/17` 的假设 12 曾"证伪"过求解器替换，但它测的是 t4/t6 的**成功率**，而且是在
**CPU** 上换 CG。抖动是一个当时没有测过的量。所以这里换指标重测。

指标不用成功率（它是终点、噪声大），用**非目标物体的速度**：机器人没碰它们，
它们的动能只能来自求解器残差。安静的场景该接近 0。
"""
import os, sys, json, time
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/rlinf_run"); sys.path.insert(0, "/root/openvla-oft/scripts")

import numpy as np, torch, mujoco
from omegaconf import OmegaConf
import mjwarp_libero_env as mjwarp_env
import rlinf_turbovla_policy as tvp

SUITE  = os.environ.get("JT_SUITE", "libero_10")
TASK   = int(os.environ.get("JT_TASK", "0"))
SOLVER = os.environ.get("JT_SOLVER", "cg")        # cg | newton | benchmark
WORLDS = int(os.environ.get("JT_WORLDS", "2"))
EPOCHS = int(os.environ.get("JT_EPOCHS", "2"))
STEPS  = int(os.environ.get("JT_STEPS", "528"))
SETTLE = int(os.environ.get("JT_SETTLE", "0"))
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
    "is_eval": True, "physics_solver": SOLVER,
    "mjwarp_compatibility": "zero_box_mesh_margins",
    "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
    "use_rel_reward": True, "reward_mode": "predicate_progress",
    "reset_gripper_open": True, "nonfinite_guard": True,
    "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
    "settle_steps": SETTLE, "init_params": {"camera_heights": 256, "camera_widths": 256},
})
env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=WORLDS, seed_offset=0, total_num_processes=1)
sub = env.subs[0]
mjm = sub.env.mjm
print("[jitter] task=%s/%d solver=%s worlds=%d epochs=%d settle=%d"
      % (SUITE, TASK, SOLVER, WORLDS, EPOCHS, SETTLE), flush=True)
print("[jitter] 语言: %s" % sub.language, flush=True)
# MJWarp 侧的 opt 字段名与 MuJoCo 不是一一对应（`impratio` 就不存在），
# 而"哪些求解器参数真的过去了"正是这个探针要回答的问题之一，所以逐个探而
# 不是假定。一个 AttributeError 让整臂白跑过一次。
def _opt(name):
    v = getattr(sub.env._m.opt, name, None)
    if v is None:
        return "缺失"
    try:
        arr = v.numpy()
        return arr.reshape(-1)[0] if arr.size else "空"
    except Exception:
        return v
print("[jitter] MJCF 声明 : solver=%d iterations=%d ls_iterations=%d cone=%d impratio=%.1f"
      % (int(mjm.opt.solver), int(mjm.opt.iterations), int(mjm.opt.ls_iterations),
         int(mjm.opt.cone), float(mjm.opt.impratio)), flush=True)
print("[jitter] MJWarp 生效: " + "  ".join(
    "%s=%s" % (k, _opt(k)) for k in
    ("solver", "iterations", "ls_iterations", "cone", "impratio", "timestep",
     "integrator", "tolerance", "ls_tolerance")), flush=True)
print("[jitter] MJWarp opt 的全部字段: %s"
      % sorted(n for n in dir(sub.env._m.opt) if not n.startswith("_")), flush=True)

# 自由体的 DOF 区间与名字
objs = []
for b in range(mjm.nbody):
    a = mjm.body_jntadr[b]
    if a < 0 or int(mjm.jnt_type[a]) != int(mujoco.mjtJoint.mjJNT_FREE):
        continue
    nm = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or str(b)
    objs.append((nm, int(mjm.jnt_dofadr[a])))
print("[jitter] 自由体: %s" % ", ".join(n for n, _ in objs), flush=True)

def snapshot():
    """每个自由体的线速度模长与角速度模长，逐 world。"""
    qv = sub.env._d.qvel.numpy()
    if qv.ndim == 1:
        qv = qv[None]
    out = {}
    for nm, adr in objs:
        lin = np.linalg.norm(qv[:, adr:adr + 3], axis=1)
        ang = np.linalg.norm(qv[:, adr + 3:adr + 6], axis=1)
        out[nm] = (lin, ang)
    return out

records, t0 = [], time.time()
for ep in range(EPOCHS):
    obs = env.reset(randomize=False)
    obs = obs[0] if isinstance(obs, tuple) else obs
    per_chunk = []
    done = 0
    while done < STEPS:
        with torch.no_grad():
            act, _ = policy.predict_action_batch(env_obs=obs, do_sample=False,
                                                 calculate_logprobs=False, calculate_values=False)
        out = env.chunk_step(act)
        ol = out[0]
        obs = ol[-1] if isinstance(ol, list) else ol
        snap = snapshot()
        # 夹爪开合：动作最后一维，-1 开 +1 合
        grip = float(act[:, :, 6].mean().item())
        row = {"chunk": len(per_chunk), "t": len(per_chunk) * 12 / 20.0, "grip": round(grip, 3)}
        for nm, (lin, ang) in snap.items():
            row[nm] = [round(float(lin.max()), 4), round(float(ang.max()), 4)]
        per_chunk.append(row)
        done += act.shape[1]
    succ = env._success_once.detach().cpu().numpy().astype(int).tolist()
    records.append({"epoch": ep, "success": succ, "chunks": per_chunk})
    peak_lin = max(max(r[nm][0] for nm, _ in objs) for r in per_chunk)
    peak_ang = max(max(r[nm][1] for nm, _ in objs) for r in per_chunk)
    print("[jitter] epoch %d  success=%s  峰值线速度 %.3f m/s  峰值角速度 %.3f rad/s  (%.0fs)"
          % (ep, succ, peak_lin, peak_ang, time.time() - t0), flush=True)

out = "/root/rlinf_run/jitter_t%d_%s.json" % (TASK, SOLVER)
json.dump({"suite": SUITE, "task": TASK, "solver": SOLVER, "settle": SETTLE,
           "objects": [n for n, _ in objs], "records": records,
           "mjcf": {"solver": int(mjm.opt.solver), "iterations": int(mjm.opt.iterations),
                    "ls_iterations": int(mjm.opt.ls_iterations), "cone": int(mjm.opt.cone),
                    "impratio": float(mjm.opt.impratio)}},
          open(out, "w"), indent=1)
print("[jitter] 写出 %s" % out, flush=True)
