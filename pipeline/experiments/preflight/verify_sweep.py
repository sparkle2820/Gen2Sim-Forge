#!/usr/bin/env python3
"""两个 worker 的有序扫描是否真的互不相交 —— 按初始状态本身判，不按游标判。

`test_ordered_reset_sweep.py` 里的算术和接线都是静态的：前者跑的是测试自带的
`_Sweeper`，后者只 grep 源码。两者都能通过而运行时仍旧重叠（比如 offset 传进去
了却被别处覆盖）。所以这里按仓库的规矩，用一个**不含同一份逻辑**的工具验证：
直接对每次 reset 后的 qpos 取指纹，数不同的状态有几个。

产线形态：2 个 worker × 每任务 2 个 world × 5 轮 = 名义 20 集。
修好之后应当是 20 个不同的初始状态；修之前是 10 个，各出现两次。
"""
import os, sys
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
import _modpath; _modpath.setup_remote()

import numpy as np, torch
from omegaconf import OmegaConf
import mjwarp_libero_env as mjwarp_env

WORKERS, WORLDS, EPOCHS = 2, 2, 5

def cfg_for():
    return OmegaConf.create({
        "task_specs": [{"suite": "libero_10", "task_id": 0, "training_task_slot": 0}],
        "total_num_envs": WORLDS, "max_episode_steps": 528,
        "max_steps_per_rollout_epoch": 528, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "cg",
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "settle_steps": 0, "init_params": {"camera_heights": 64, "camera_widths": 64},
    })

torch.cuda.set_device(0)
seen, per_worker = [], {}
for w in range(WORKERS):
    env = mjwarp_env.MJWarpLiberoEnv(cfg_for(), num_envs=WORLDS, seed_offset=w,
                                     total_num_processes=WORKERS)
    mine = []
    for _ in range(EPOCHS):
        env.reset(randomize=False)
        qpos = env.subs[0].env._d.qpos.numpy()
        if qpos.ndim == 1:
            qpos = qpos[None]
        for row in qpos:
            # 顺序敏感的加权和：纯求和分不出置换
            fp = float(np.dot(np.asarray(row, dtype=np.float64),
                              np.arange(1, len(row) + 1, dtype=np.float64)))
            mine.append(round(fp, 6))
    per_worker[w] = mine
    seen += mine
    del env
    torch.cuda.empty_cache()

print()
print("名义集数        : %d  (%d worker × %d world × %d 轮)"
      % (len(seen), WORKERS, WORLDS, EPOCHS))
print("不同的初始状态  : %d" % len(set(seen)))
for w in range(WORKERS):
    print("  worker %d 内部 : %d 个不同 / %d 集" % (w, len(set(per_worker[w])), len(per_worker[w])))
overlap = set(per_worker[0]) & set(per_worker[1])
print("两 worker 交集  : %d 个状态" % len(overlap))
print()
if len(set(seen)) == len(seen) and not overlap:
    print("✅ 通过：%d 集就是 %d 个不同初始状态，两 worker 不相交" % (len(seen), len(seen)))
else:
    print("❌ 未通过：名义 %d 集实为 %d 个不同状态；交集 %d 个"
          % (len(seen), len(set(seen)), len(overlap)))
    sys.exit(1)
