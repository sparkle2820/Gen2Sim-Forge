#!/usr/bin/env python3
"""Run the REAL RLinf evaluation stack on ONE task for a handful of steps.

This is the feedback loop the investigation lacked.  The production evaluation
takes ~2h per suite and the direct-driven probe ~40min, so hypotheses were being
tested far slower than they were being generated -- which is why a dozen of them
were falsified at the wrong layer.

What makes it fast enough to iterate on:

* **one task**, not a suite -- MJWarp builds one render context per distinct
  model at ~0.87 GiB, so a single task fits in ~5 GiB and can share a card with
  a running evaluation instead of waiting for it
* **a few control steps**, not 528 -- the question is *where the two paths first
  differ*, and that is visible in the first steps
* a **separate file** from `rlinf_suite_frozen_eval.py`, so editing it cannot
  corrupt a running suite sweep (bash reads scripts by byte offset; overwriting
  one mid-run already cost a `rc=2`)

It goes through `EnvWorker` + `MultiStepRolloutWorker` + Ray exactly as the
production evaluation does, which is the entire point: the direct-driven probe
reproduces none of the failure, so the difference is somewhere in this stack.

`eval_trace_hook` patches `MJWarpLiberoEnv`, so the same instrumentation covers
this driver and the probe -- run both, diff the traces, and the first differing
step names the layer.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf, open_dict

for _path in ("/root/rlinf_run", "/root/openvla-oft/scripts", "/root/TurboVLA"):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import eval_trace_hook  # noqa: E402
import mjwarp_libero_env as mjwarp_env  # noqa: E402
import rlinf_turbovla_policy as turbovla_policy  # noqa: E402

eval_trace_hook.install()
turbovla_policy.register_with_rlinf("turbovla", force=True)
mjwarp_env.register_with_rlinf("libero")

from rlinf.config import validate_cfg  # noqa: E402
from rlinf.scheduler import Channel, Cluster  # noqa: E402
from rlinf.utils.placement import HybridComponentPlacement  # noqa: E402
from rlinf.workers.env.env_worker import EnvWorker  # noqa: E402
from rlinf.workers.rollout.hf.huggingface_worker import (  # noqa: E402
    MultiStepRolloutWorker,
)

SUITE = os.environ.get("TRACE_SUITE", "libero_10")
# 多任务：按任务数二分，定位「单任务正常、多任务塌陷」的阈值。
# 每个 distinct model 要一份 ~0.87 GiB 的 render context，所以任务数决定显存，
# world 数不决定 —— 全量 10 任务约 12.7 GiB，与运行中的重测挤同一张卡不安全。
TASKS = [int(x) for x in os.environ.get("TRACE_TASKS", os.environ.get("TRACE_TASK", "6")).split(",")]
TASK = TASKS[0]
WORLDS = int(os.environ.get("TRACE_WORLDS", "4"))
STEPS = int(os.environ.get("TRACE_STEPS", "60"))     # control steps, 5 chunks
SEED = int(os.environ.get("TRACE_SEED", "20260824"))


class TracedEnvWorker(EnvWorker):
    """Install the trace hook INSIDE the Ray worker process.

    Patching `MJWarpLiberoEnv` in the driver process does nothing: the env lives
    in a Ray worker, which is a separate interpreter that imports the class
    fresh.  The first attempt at this produced an empty trace file and a clean
    exit -- the silent-success failure mode this repo keeps paying for.

    `init_worker` is the seam that runs in the worker, so the patch lands where
    the env is actually built.  Doing it here rather than in `sitecustomize.py`
    keeps it out of every other process on the box -- including the suite sweep
    that may be running on the other card.
    """

    def init_worker(self):
        import eval_trace_hook as hook

        hook.install(os.environ.get("EVAL_TRACE_PATH"))
        return super().init_worker()


class TracedRolloutWorker(MultiStepRolloutWorker):
    """Honour the requested `do_sample` instead of deriving it from temperature.

    RLinf's eval branch computes
    ``do_sample = temperature_eval > 0`` and never reads ``do_sample``; with our
    ``temperature_eval: 1.0`` that silently turns sampling on.  For a trace we
    need the run to be reproducible, so the request is enforced here and the
    effective value is printed rather than assumed.
    """

    def setup_sample_params(self):
        super().setup_sample_params()
        want = os.environ.get("TRACE_DO_SAMPLE", "0") == "1"
        self._eval_sampling_params["do_sample"] = want
        if not want:
            self._eval_sampling_params["temperature"] = 1.0
        print(f"[eval-trace] effective do_sample={want}", flush=True)


@hydra.main(
    version_base="1.1",
    config_path="/root/rlinf_run/config",
    config_name="turbovla_ppo_global",
)
def main(cfg) -> None:
    with open_dict(cfg):
        cfg.rollout.model = OmegaConf.create(
            OmegaConf.to_container(cfg.actor.model, resolve=True)
        )
        cfg.runner.only_eval = True
        cfg.runner.ckpt_path = None          # base arm: residual stays zero
        cfg.runner.resume_dir = None
        cfg.runner.val_check_interval = -1
        cfg.actor.seed = SEED
        cfg.rollout.sampling_params.do_sample = False
        # One task only: bypass the suite-wide compiled plan so a single render
        # context is built.  `task_specs` is the multi-suite contract the env
        # already speaks.
        cfg.env.eval.task_specs = [
            {"suite": SUITE, "task_id": t, "training_task_slot": i}
            for i, t in enumerate(TASKS)
        ]
        for dead in ("task_suite_name", "task_ids", "training_task_slots"):
            if dead in cfg.env.eval:
                del cfg.env.eval[dead]
        cfg.env.eval.total_num_envs = WORLDS
        cfg.env.eval.rollout_epoch = 1
        cfg.env.eval.max_steps_per_rollout_epoch = STEPS
        cfg.env.eval.max_episode_steps = 528
        cfg.env.eval.auto_reset = False
        cfg.env.eval.ignore_terminations = False
        cfg.env.eval.seed = SEED
        cfg.env.eval.is_eval = True
        cfg.env.eval.physics_solver = "cg"
        # settle_steps 是本次调查的变量：实测 settle 会把带穿模的初始状态弹开，
        # 10 步恰好停在爆发中途（物体飞出 1.36 m），0 步则场景静止（qvel=0）。
        if os.environ.get("TRACE_SETTLE"):
            cfg.env.eval.settle_steps = int(os.environ["TRACE_SETTLE"])

    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster,
                      distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = TracedRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"))
    rollout_group.init_worker().wait()

    env_group = TracedEnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"))
    env_group.init_worker().wait()

    env_channel = Channel.create("TraceEnv")
    rollout_channel = Channel.create("TraceRollout")
    env_handle = env_group.evaluate(input_channel=env_channel,
                                    rollout_channel=rollout_channel)
    rollout_handle = rollout_group.evaluate(input_channel=rollout_channel,
                                            output_channel=env_channel)
    env_results = [row for row in env_handle.wait() if row is not None]
    rollout_handle.wait()

    # 成绩要从 worker 返回值里取，不能靠 trace 反推：trace 记的是指纹，不是成败。
    import numpy as np
    total = succ = 0
    for rank, result in enumerate(env_results):
        if not isinstance(result, dict) or "success_once" not in result:
            continue
        arr = result["success_once"]
        arr = arr.detach().cpu().numpy() if hasattr(arr, "detach") else np.asarray(arr)
        arr = arr.reshape(-1).astype(bool)
        succ += int(arr.sum()); total += int(arr.size)
        print(f"[eval-trace] rank {rank}: {int(arr.sum())}/{arr.size} {arr.astype(int).tolist()}",
              flush=True)
    if total:
        print(f"[eval-trace] SUCCESS {succ}/{total} = {succ / total * 100:.1f}%", flush=True)
    # 逐任务：按 episode 自带的 `training_task_slot` 归属。
    #
    # ⚠ 绝不能按位置切块。`EnvWorker` 用布尔掩码发送 episode 指标
    # (`infos["episode"][key][newly_done]`)，world 身份在那里被丢弃，各 chunk
    # 的结果按**完成顺序**拼接；成功的 episode 提前终止、失败的跑满步数，于是
    # 成功全部排在前面。按位置切块读到的是一个排好序的数组，会报出一个与任务
    # 无关、单调递减的“逐任务成功率”。
    #
    # 本文件第一版就是按位置切块的，于是它在验证修复时给出了与修复前一模一样
    # 的结果 —— 用带着同一个缺陷的工具去验证修复，什么也验证不了。
    tally = {t: [0, 0] for t in TASKS}
    slot_to_task = {i: t for i, t in enumerate(TASKS)}
    unattributed = 0
    for result in env_results:
        if not isinstance(result, dict) or "success_once" not in result:
            continue
        if "training_task_slot" not in result:
            print("[eval-trace] ⚠ 结果里没有 training_task_slot，无法归属；"
                  "位置不是合法替代（数组是完成顺序）", flush=True)
            break
        arr = result["success_once"]
        arr = arr.detach().cpu().numpy() if hasattr(arr, "detach") else np.asarray(arr)
        slots = result["training_task_slot"]
        slots = slots.detach().cpu().numpy() if hasattr(slots, "detach") else np.asarray(slots)
        for ok, slot in zip(arr.reshape(-1).astype(bool), slots.reshape(-1).astype(int)):
            t = slot_to_task.get(int(slot))
            if t is None:
                unattributed += 1
                continue
            tally[t][0] += int(ok); tally[t][1] += 1
    for t in TASKS:
        s_, n_ = tally[t]
        print(f"[eval-trace] task {t}: {s_}/{n_}", flush=True)
    if unattributed:
        print(f"[eval-trace] ⚠ {unattributed} 个 episode 的 slot 不在计划内", flush=True)

    print(f"[eval-trace] done suite={SUITE} tasks={TASKS} worlds={WORLDS} "
          f"steps={STEPS} trace={os.environ['EVAL_TRACE_PATH']}", flush=True)


if __name__ == "__main__":
    main()
