#!/usr/bin/env python3
"""闭环观察：真实策略在 MJWarp 上跑失败任务，存视频 + 逐步谓词 gap。

为什么必须做这个：此前所有探针都是**开环**的（自由落体、固定 ctrl 的臂、空夹爪
闭合、演示动作回放），而失败只在真实闭环抓取时发作，所以那些探针系统性地看不到
它。用「与 CPU 的轨迹偏离度」当代理指标也被证明不可靠：`disable_nativeccd` 让
接触一致性变好、偏离度却变大。

这里直接看机器人做了什么。同一进程里跑一个失败任务和一个对照任务，逐控制步记录
每条 BDDL 谓词的真值与 gap（`predicate_measurements` 提供），并存下 agentview
视频。三种画面对应三种完全不同的病因：
  * 臂没走到目标 -> 感知/控制映射
  * 走到了、夹了、滑掉  -> 摩擦/接触力
  * 做完了但没判成功    -> 谓词的接触项
"""
import os, sys, json
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
import _modpath; _modpath.setup_remote()

import numpy as np, torch
from omegaconf import OmegaConf
import imageio.v2 as imageio

import mjwarp_libero_env as mjwarp_env

SUITE = os.environ.get("PROBE_SUITE", "libero_10")
TASKS = [int(x) for x in os.environ.get("PROBE_TASKS", "6,2").split(",")]
STEPS = int(os.environ.get("PROBE_STEPS", "528"))
OUTDIR = os.environ.get("PROBE_OUTDIR", os.path.join(os.environ.get("PIPELINE_RUNS", "/root/runs"), "closed_loop"))
# Overridable so this same script can probe the official, un-fine-tuned
# checkpoint (e.g. .../checkpoints/libero/long.pth -- libero_10's official
# checkpoint, NOT spatial.pth; see docs/08 "checkpoint 文件名不能从套件名
# 推导") through the exact same MJWarp pipeline turbovla_step_2200.pth runs
# through. Every MJWarp number this investigation has produced -- including
# the four-suite table currently running -- used turbovla_step_2200.pth;
# nobody had run the official weights through this (now bug-fixed) pipeline
# before FIX_REPORT.md §11 asked the question.
CKPT = os.environ.get(
    "PROBE_CKPT",
    "/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_20260809/ckpt/turbovla_step_2200.pth",
)
# 生产默认回到 NEWTON（与 run_suite_eval.sh / compile_global_run.py 一致）；
# CG 仅在显式要求时保留作历史/负对照，不再是这个探针脚本自己的默认值。
SOLVER = os.environ.get("PROBE_SOLVER", "newton")
# How many ordered-reset-state episodes to run per task. >1 advances this
# worker's reset cursor across consecutive states (0, 1, 2, ... -- see
# `test_ordered_reset_sweep.py`), matching CPU-strict's own state 0..N-1
# convention so the two sides stay paired. Only episode 0's video/trace are
# written (N videos for a coarse yes/no comparison is not the point); every
# episode's success_once/success_final are recorded in the summary JSON.
EPISODES = int(os.environ.get("PROBE_EPISODES", "1"))
# Default ON per explicit user direction: stop recording the instant
# success_once first fires, instead of always running the full STEPS
# horizon. Trade-off, stated plainly rather than silently: this means a
# "success" video/trace can no longer show whether the achieved state held
# for the rest of the episode or got knocked back out afterward (that
# distinction is exactly how `freeze_worlds_on_success`, FIX_REPORT.md §6,
# was originally found -- t4/t6/t9 all had success_once=True but
# success_final=False). Set PROBE_EARLY_STOP=0 to go back to full-horizon
# recording when that distinction is the thing being investigated.
EARLY_STOP = os.environ.get("PROBE_EARLY_STOP", "1") == "1"
# Which policy family drives the rollout. The MJWarp env and the frame
# convention are identical either way -- only the bridge differs -- so the
# same probe can record a cross-architecture comparison without a second
# copy of this file drifting from it.
POLICY = os.environ.get("PROBE_POLICY", "turbovla")
# Shading composition, stated rather than inherited. `run_suite_eval.sh`
# exports MJWARP_GL_CLAMP_ORDER=1; this probe is launched standalone and used
# to silently pick up the old 0 default, which blows the table out to white on
# libero_10 t2/t3/t8/t9. Measured on t2 (official OpenVLA-OFT, n=20): 12/20 at
# 0 versus 20/20 at 1 -- every failure was the renderer, not the physics.
os.environ.setdefault("MJWARP_GL_CLAMP_ORDER",
                      os.environ.get("PROBE_GL_CLAMP_ORDER", "1"))

os.makedirs(OUTDIR, exist_ok=True)

if POLICY == "turbovla":
    import rlinf_turbovla_policy as tvp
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
elif POLICY == "openvla_oft":
    import openvla_oft_policy as ovp
    torch.cuda.set_device(0); torch.cuda.init()
    # MJWarp frames -> policy convention, stated explicitly (the bridge
    # refuses to guess; omitting it measured 0/20 on libero_10/t0).
    policy = ovp.build_from_cfg(CKPT, image_transform="mjwarp_hflip")
else:
    raise ValueError(f"unknown PROBE_POLICY={POLICY!r}")
print(f"[probe] 策略已加载 policy={POLICY} ckpt={CKPT}", flush=True)

for tid in TASKS:
    cfg = OmegaConf.create({
        "task_specs": [{"suite": SUITE, "task_id": tid, "training_task_slot": 0}],
        "total_num_envs": 1, "max_episode_steps": STEPS,
        "max_steps_per_rollout_epoch": STEPS, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": SOLVER,
        # 与 compile_global_run.py 现在的生产默认一致（matrix_damping 的默认值
        # 已经在 WarpTorqueOSC 构造处修过，这里不用重复传；freeze_worlds_on_
        # success 此前从没在任何一次完整套件评测里真正生效过，见 FIX_REPORT.md
        # §9 —— 这个探针脚本现在补上，不能再漏）。
        "newton_pivot_floor": True,
        "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": 256, "camera_widths": 256},
    })
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=1, seed_offset=0)
    sub = env.subs[0]
    episode_results = []
    # Keep the FIRST success and the FIRST failure separately (not just
    # episode 0) -- episode 0 landing on either outcome is a coin flip
    # (ordered-reset state 0 has no special status), and a failure mode
    # cannot be characterized from a trace that happens to be a success.
    # SAVE_KINDS env var picks which kinds this run bothers keeping frames
    # for at all (both by default; PROBE_SAVE=fail_only skips buffering
    # frames for episodes once a success has already been captured, so a
    # rerun aimed only at reproducing a known failure state doesn't waste
    # memory recording successes it doesn't need).
    SAVE_KINDS = set(os.environ.get("PROBE_SAVE", "success,fail").split(","))
    kept = {}  # "success" | "fail" -> {"frames":..., "trace":..., "episode_idx":...}
    for episode_idx in range(EPISODES):
        # randomize=False：按顺序回放初始状态库，与评测一致。默认的
        # randomize=True 会抽到评测口径之外的初始状态，那样连对照任务都
        # 复现不出来。重复调用 reset() 会推进这个 worker 自己的游标，走到
        # 下一个 ordered state（EPISODES>1 时用来配 CPU-strict 的 state 0..N-1）。
        obs = env.reset(randomize=False)
        obs = obs[0] if isinstance(obs, tuple) else obs
        if episode_idx == 0:
            print(f"[probe] {SUITE}/{tid}: {sub.language}", flush=True)
        this_frames, this_trace = [], []

        def grab(o):
            img = o["main_images"]
            img = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
            if img.ndim == 4 and img.shape[1] in (1, 3):
                img = np.transpose(img, (0, 2, 3, 1))
            if img.dtype != np.uint8:
                img = (img * 255).clip(0, 255).astype(np.uint8) if img.max() <= 1.5 else img.astype(np.uint8)
            return img[0][:, ::-1]                 # 存成策略实际看到的朝向

        done_steps = 0
        while done_steps < STEPS:
            # ⚠ 每个**控制步**存一帧，不是每个动作块存一帧。
            # 先前每块只存最后一帧，于是 528 步的 episode 只得到 44 帧：20fps
            # 播放只有 2.2 秒，比真实仿真时间（26.4 秒）快 12 倍，而且丢掉
            # 11/12 的帧。后果不只是"看不清"——欠采样会把连续运动混叠成跳跃，
            # 让人误以为物理在抖。
            this_frames.append(grab(obs))
            with torch.no_grad():
                env_action, _ = policy.predict_action_batch(env_obs=obs, do_sample=False,
                                                            calculate_logprobs=False,
                                                            calculate_values=False)
            act = env_action.detach().cpu().float()
            if act.ndim == 2:
                act = act.unsqueeze(1)
            obs_list, rew, term, trunc, info = env.chunk_step(act)
            # chunk_step 返回块内每一步的观测；全部收下，这才是真实帧率。
            if isinstance(obs_list, list):
                for mid in obs_list[:-1]:
                    this_frames.append(grab(mid))
                obs = obs_list[-1]
            else:
                obs = obs_list
            done_steps += act.shape[1]
            try:
                truth, gap = sub.predicate_measurements()
                this_trace.append({"step": done_steps,
                              "truth": np.asarray(truth).reshape(-1).tolist(),
                              "gap": [round(float(x), 4) for x in np.asarray(gap).reshape(-1)]})
            except Exception as exc:
                this_trace.append({"step": done_steps, "err": repr(exc)[:60]})

            if EARLY_STOP and bool(np.asarray(env._success_once.cpu()).reshape(-1)[0]):
                break

        # 评测口径是 success_once（整段里是否成功过），不是末状态的瞬时谓词：
        # 物体放好后又被碰开，末状态判否而 success_once 判是。EARLY_STOP 打开时
        # success_final 在提前 break 的那一刻等于 success_once（true）——它不再
        # 回答"到528步结束时是否还保持成功"，只回答"这次 break 是不是因为成功"。
        succ = bool(np.asarray(env._success_once.cpu()).reshape(-1)[0])
        succ_final = bool(np.asarray(env._success().cpu()).reshape(-1)[0])
        episode_results.append({
            "episode_idx": episode_idx, "success_once": succ,
            "success_final": succ_final, "steps": done_steps,
            "stopped_early": bool(EARLY_STOP and succ),
        })
        print(f"[probe] {SUITE}/{tid} ep{episode_idx} success_once={succ} "
              f"末状态={succ_final} steps={done_steps}", flush=True)
        kind = "success" if succ else "fail"
        if kind in SAVE_KINDS and kind not in kept:
            kept[kind] = {"frames": this_frames, "trace": this_trace,
                          "episode_idx": episode_idx}

    # 每种 kind（success/fail）各存第一次遇到的那条视频/逐步 trace，不是
    # episode 0——episode 0 落在哪个结果上是随初始状态摆的，只存 episode 0
    # 在失败率不是 0% 或 100% 时会经常拿到跟另一个 kind 无关的那一条,想看
    # 失败模式就得专门再跑一次。EPISODES 张视频对"粗略是否复现"没有意义，
    # 逐 episode 的 success 已经全部进了 summary JSON。
    n_succ = sum(1 for r in episode_results if r["success_once"])
    saved_videos = {}
    for kind, payload in kept.items():
        vid = os.path.join(OUTDIR, f"{SUITE}_t{tid}_mjwarp_{kind}.mp4")
        imageio.mimsave(vid, payload["frames"], fps=20)
        saved_videos[kind] = {"path": vid, "episode_idx": payload["episode_idx"]}
        print(f"[probe] {SUITE}/{tid} saved {kind} video: episode_idx="
              f"{payload['episode_idx']} 帧数={len(payload['frames'])} 路径={vid}",
              flush=True)
        tr = payload["trace"]
        if tr and "gap" in tr[0]:
            g0 = tr[0]["gap"]; gm = [min(t["gap"][i] for t in tr if "gap" in t) for i in range(len(g0))]
            gl = tr[-1]["gap"]
            print(f"[probe]   谓词 gap（{kind}, episode {payload['episode_idx']}）起始={g0} "
                  f"最小={[round(x,4) for x in gm]} 结束={gl}", flush=True)

    with open(os.path.join(OUTDIR, f"{SUITE}_t{tid}_trace.json"), "w") as fh:
        json.dump({"suite": SUITE, "task_id": tid, "language": sub.language,
                   "checkpoint": CKPT, "solver": SOLVER,
                   "episodes": episode_results,
                   "success_rate": n_succ / len(episode_results),
                   "saved_videos": saved_videos,
                   "traces": {kind: payload["trace"] for kind, payload in kept.items()}},
                  fh, indent=1)
    print(f"[probe] {SUITE}/{tid} SUMMARY success_once={n_succ}/{len(episode_results)} "
          f"checkpoint={CKPT} solver={SOLVER} kinds_saved={sorted(kept.keys())}", flush=True)
