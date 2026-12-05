#!/usr/bin/env python3
"""Per-step fingerprints of what the env hands out and what it is driven with.

The whole investigation stalled for a day because there was no feedback loop:
the RLinf evaluation takes ~2h and the direct-driven probe ~40min, so every
hypothesis was tested at hypothesis-generation speed rather than at
measurement speed.  Both paths run the *same* `MJWarpLiberoEnv`, so patching
that one class instruments both — no duplicated instrumentation to drift.

What is recorded, per control step and per world:

* ``obs``   -- fingerprint of the observation the env emitted
* ``act``   -- fingerprint of the chunk actions the env was driven with
* ``task``  -- the world's task key, so a misrouted action is visible directly

Fingerprints are order-sensitive sums over float64, which is enough to answer
"is this the same tensor" without storing images.  The comparison that matters
is *which step first differs*, and in which of the two quantities: an obs
divergence means the environments diverged, an action divergence with matching
obs means the policy or the transport did.

Import this module for its side effect, or call :func:`install`.  Set
``EVAL_TRACE_PATH`` to choose the output file.
"""

from __future__ import annotations

import json
import os
import sys

_INSTALLED = False


def _fingerprint(value) -> list:
    """Per-row fingerprint, cheap and order-sensitive. One float per world."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().to(torch.float64).numpy()
    else:
        arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return [float(arr)]
    flat = arr.reshape(arr.shape[0], -1)
    # Weighted sum: a pure sum cannot tell a permutation of a row from itself,
    # and permuted rows are exactly one of the failure modes under test.
    weights = np.arange(1, flat.shape[1] + 1, dtype=np.float64)
    return [round(float(x), 6) for x in (flat * weights).sum(axis=1)]


def install(path: str | None = None) -> str:
    """Patch `MJWarpLiberoEnv` so every observe/step is recorded. Idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return os.environ["EVAL_TRACE_PATH"]

    for candidate in ("/root/openvla-oft/scripts",):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    import mjwarp_libero_env as env_mod

    out = path or os.environ.get("EVAL_TRACE_PATH", "/root/rlinf_run/eval_trace.jsonl")
    # 每个 rank 写自己的文件：多个 Ray worker 打开同一个路径会互相截断，
    # 得到的是一份看起来完整、实则缺行的 trace。
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or str(os.getpid())
    root, ext = os.path.splitext(out)
    out = f"{root}.rank{rank}{ext}"
    os.environ["EVAL_TRACE_PATH"] = out
    handle = open(out, "w", buffering=1)

    cls = env_mod.MJWarpLiberoEnv
    original_observe = cls._observe
    original_chunk_step = cls.chunk_step

    def _tasks(self):
        try:
            per_task = self.num_envs // len(self.subs)
            return [f"{s}/{t}" for s, t in zip(self.task_suites, self.task_ids)
                    for _ in range(per_task)]
        except Exception:
            return []

    def observe(self):
        obs = original_observe(self)
        step = getattr(self, "_trace_step", 0)
        # 观测**当下**的物体位置。之前只在 chunk 之后记录，拿不到 reset 瞬间的
        # 状态，而「策略第一次看到的场景是否已经就位」正是要问的。
        if os.environ.get("EVAL_TRACE_BODIES", "0") == "1":
            handle.write(json.dumps({
                "kind": "bodies_at_obs", "step": step, "xpos": _bodies(self),
            }, ensure_ascii=False) + "\n")
        handle.write(json.dumps({
            "kind": "obs", "step": step,
            "main": _fingerprint(obs["main_images"]),
            "state": _fingerprint(obs["states"]),
            "task": _tasks(self),
            "lang": list(obs.get("task_descriptions", []))[:64],
        }, ensure_ascii=False) + "\n")
        return obs

    def _predicates(self):
        """逐 world 的谓词真值与 gap —— 用来分清「没做成」与「做成了没记上」。

        `success_once` 为 0 有两种可能：机器人没完成任务，或者完成了但判定没记上。
        谓词的 gap 会显示它离满足有多远：gap 一路收敛到接近 0 却仍判否，指向记账；
        gap 从头到尾很大，指向确实没做成。
        """
        try:
            import numpy as np
            truth, gap = [], []
            for sub in self.subs:
                t, g = sub.predicate_measurements()
                t = np.asarray(t); g = np.asarray(g)
                # 每个 sub 返回 [world, pred]；压成逐 world 的「全部满足」与「最大 gap」
                # 逐 world × 逐谓词都留着。压成 max 会丢掉「哪一条谓词卡住」这一维，
                # 而对多目标任务（"put BOTH x and y"）那正是要问的问题。
                t2 = t if t.ndim > 1 else t[:, None]
                g2 = g if g.ndim > 1 else g[:, None]
                truth += [[bool(v) for v in row] for row in t2]
                gap += [[round(float(v), 4) for v in row] for row in g2]
            return truth, gap
        except Exception as exc:      # 谓词不可用时不能让追踪本身失败
            return None, repr(exc)[:60]

    def _bodies(self):
        """每个自由体的世界坐标 —— 回答「机器人实际搬动了哪些物体」。

        谓词只盯目标物体。若目标全程不动而别的物体在动，说明策略搬错了对象，
        那与「抓取失败」是完全不同的病因，靠成功率和 gap 都看不出来。
        """
        try:
            import numpy as np, mujoco
            out = {}
            for si, sub in enumerate(self.subs):
                mjm = sub.env.mjm
                xpos = sub.env._d.xpos.numpy()
                if xpos.ndim == 2:
                    xpos = xpos[None, :, :]
                try:
                    xquat = sub.env._d.xquat.numpy()
                    if xquat.ndim == 2:
                        xquat = xquat[None, :, :]
                except Exception:
                    xquat = None
                for b in range(mjm.nbody):
                    adr = mjm.body_jntadr[b]
                    if adr < 0 or int(mjm.jnt_type[adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
                        continue
                    nm = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or str(b)
                    # 位置 + 姿态。只记位置漏掉「罐头翻倒」这一类事件：罐子绕底边
                    # 倾覆时质心水平位移可以只有几毫米，位置读数看上去几乎静止，
                    # 而画面上是一次明显的倒下。四元数把这一维补回来。
                    out[nm] = [[round(float(v), 4) for v in xpos[w, b]]
                               for w in range(xpos.shape[0])]
                    if xquat is not None:
                        out[nm + "@quat"] = [[round(float(v), 4) for v in xquat[w, b]]
                                             for w in range(xquat.shape[0])]
            return out
        except Exception as exc:
            return {"_err": repr(exc)[:60]}

    def chunk_step(self, chunk_actions):
        actions = (chunk_actions["actions"]
                   if isinstance(chunk_actions, dict) else chunk_actions)
        step = getattr(self, "_trace_step", 0)
        handle.write(json.dumps({
            "kind": "act", "step": step,
            "act": _fingerprint(actions),
            "task": _tasks(self),
        }, ensure_ascii=False) + "\n")
        self._trace_step = step + 1
        result = original_chunk_step(self, chunk_actions)
        if os.environ.get("EVAL_TRACE_BODIES", "0") == "1":
            handle.write(json.dumps({
                "kind": "bodies", "step": step, "xpos": _bodies(self),
            }, ensure_ascii=False) + "\n")
        if os.environ.get("EVAL_TRACE_PREDICATES", "0") == "1":
            truth, gap = _predicates(self)
            handle.write(json.dumps({
                "kind": "pred", "step": step, "truth": truth, "gap": gap,
                "success_once": [int(x) for x in
                                 self._success_once.detach().cpu().numpy().tolist()]
                                if hasattr(self, "_success_once") else None,
            }, ensure_ascii=False) + "\n")
        return result

    if os.environ.get("EVAL_TRACE_FIXED_STATES", "0") == "1":
        # 初始状态是随 world 数变化的：`reset(randomize=True)` 抽 N 个样本，
        # 所以 2-world 与 4-world 天然落在不同状态上，两条路径无法逐字对比。
        # 钉死成按序 0..N-1 之后，观测相同，任何动作差异才是真实差异。
        # 只在追踪时生效，不改生产默认。
        original_reset = cls.reset

        def reset(self, indices=None, randomize=None):
            return original_reset(self, indices=indices, randomize=False)

        cls.reset = reset
        print("[eval-trace] forcing fixed ordered initial states", flush=True)

    cls._trace_predicates = _predicates
    cls._trace_bodies = _bodies
    cls._observe = observe
    cls.chunk_step = chunk_step
    _INSTALLED = True
    print(f"[eval-trace] installed -> {out}", flush=True)
    return out


if os.environ.get("EVAL_TRACE", "0") == "1":
    install()
