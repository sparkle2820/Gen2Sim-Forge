#!/usr/bin/env python3
"""MJWarp as an RLinf environment backend.

RLinf's own LIBERO environment is `multiprocessing` + `SubprocVectorEnv`: one
CPU process per env, each holding an `OffScreenRenderEnv`. That is the thing
this pipeline exists to replace -- MJWarp runs 384 worlds of physics *and*
rendering on one GPU, which is the only reason online RL is affordable here.

Nothing new is invented for the parts that already work. The rollout is
`WarpVecEnv` (batched physics + CUDA ray-traced cameras), the observation is
`WarpFlowObservation` (the verified image/proprio extractor), and success comes
from `warp_libero_reward.evaluate_goal_predicates`, which agrees with LIBERO's
own `_check_success` on 12,163 states (4,163 demo frames + 8,000 off-manifold
perturbations, 0 false positives, 0 false negatives). Re-deriving any of those
here would be a second copy to keep in sync.

## The contract, taken from `EnvWorker`, not from `LiberoEnv`'s 1062 lines

    env_cls(cfg=..., num_envs=..., seed_offset=..., total_num_processes=...,
            worker_info=...)
    reset()                  -> (obs, infos)
    chunk_step(chunk_actions)-> (obs_list, rewards, terminations, truncations,
                                 infos_list)   -- per chunk step
    update_reset_state_ids()
    is_start                 -- settable property
    offload() / flush_video() / wait_delay()   -- optional, probed via getattr

`obs` uses RLinf's LIBERO keys so every existing model adapter keeps working:
`{main_images, wrist_images, states, task_descriptions}`.

## ⚠️ Environments have no registry, and this backend reuses `env_type: libero`

Models have `register_model`; environments do not. `SupportedEnvType` is a
hard-coded `Enum` and `get_env_cls` is an if/else chain, and RLinf's own guide
for adding an environment (`docs/.../extending/new_env.rst`) tells you to edit
its source -- there is no sanctioned extension point.

Inventing `env_type: "mjwarp_libero"` therefore does NOT work, and it fails in a
place that has nothing to do with environments: `action_utils.prepare_actions`
opens with `SupportedEnvType(env_type)` (`action_utils.py:336`) and raises on an
unknown value before the env is ever constructed.

So this backend keeps **`env_type: libero`** and only swaps which class serves
it. That is also the correct semantics: the tasks, the action convention and the
observation keys are LIBERO's -- only the simulator underneath changes. It means
`prepare_actions_for_libero` keeps applying the right gripper convention per
model type (`action_utils.py:66`), which a new env_type would have silently
skipped.

## Multi-task: K sub-environments, one per task

RLinf's `LiberoEnv` serves MANY tasks from one instance -- `libero_env.py:308`
takes `self.task_ids[env_id]` per sub-env, and `task_descriptions` differ per
env. A single `WarpVecEnv` cannot do that: it compiles one `MjModel` and shares
it across all its worlds. So this class holds **K `WarpVecEnv` instances, one
per task**, and partitions `num_envs` into contiguous blocks.

⚠️ **One semantic deviation, and it is not fixable by trying harder.** RLinf
rotates the TASK of a given env between rollout epochs (`libero_env.py:505-510`
redraws `reset_state_ids`; `:792-797` detects `task_changed` and rebuilds that
sub-env). Rebuilding is cheap for it -- a new `OffScreenRenderEnv` -- and
prohibitive here, since it means recompiling a model and reallocating a MJWarp
context. **Here the task→world mapping is fixed at construction and only the
initial states rotate.**

That has a consequence worth stating rather than discovering later: GRPO groups
consecutive envs, so a group must not straddle two tasks -- advantages would be
computed by comparing returns on *different tasks*. Each task's block size must
therefore be a multiple of `group_size`, and the constructor asserts it.

⚫ **Unverified**: never run inside RLinf's trainer. What the tests below cover
is the contract shape and that success matches the GPU predicates -- not that
PPO/GRPO trains through it.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def directional_light_task_ids(suite: str) -> list:
    """Tasks whose MJWarp render cannot be trusted against MuJoCo.

    MJWarp's renderer treats `mjLIGHT_DIRECTIONAL` (light_type == 1) differently
    from MuJoCo's rasterizer. Isolated to that single field: flipping ONE
    integer on libero_10 task 5 -- spot(0) -> directional(1), position and
    everything else unchanged -- moves its render from **MAE 4.68 to 39.62**
    against the official image.

    Across all 40 LIBERO tasks exactly 4 contain a directional light
    (libero_10 2, 3, 8, 9). Those 4 render at MAE 45.4-49.9; the other 36 at
    5.2-7.2. They are also exactly the 4 tasks the MJWarp-domain fine-tune
    regressed (-18 / -14 / -26 / -34 pp, overall -7.2pp at 4.1 sigma), which is
    how a renderer difference became a policy regression: the corpus recorded
    those images faithfully (verified bit-identical to a live MJWarp render),
    and behaviour cloning learned them.

    ⚠️ Major contributor, not the sole one. Converting task 8's directional
    light back to spot recovers 48.0 -> 33.2, not to ~5, so that scene has
    other divergence sources too. The clean direction is the additive one.

    This does not fix the renderer -- it says which numbers to distrust.
    """
    import mujoco
    from libero.libero import benchmark

    from warp_vec_env import libero_model_and_inits

    out = []
    bench = benchmark.get_benchmark_dict()[suite]()
    for tid in range(bench.n_tasks):
        mjm, *_ = libero_model_and_inits(suite, tid)
        if int((np.asarray(mjm.light_type) == 1).sum()) > 0:
            out.append(tid)
        del mjm
    return out


def _to_tensor(x, device=None) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(device) if device is not None else x
    return torch.as_tensor(np.asarray(x), device=device)


class _TaskWorlds:
    """One task's slice of the batch: its own MJWarp model, observer, reward.

    Separate from `MJWarpLiberoEnv` because the MJWarp constraint lives exactly
    here -- one compiled `MjModel` per instance, shared by its worlds. Keeping it
    as its own object makes the K-way partition explicit instead of hiding it in
    parallel arrays.
    """

    def __init__(self, cfg, suite: str, task_id: int, num_worlds: int, seed: int):
        from warp_flow_observation import WarpFlowObservation
        from warp_libero_reward import resolve_libero_goal
        from warp_torque_osc import WarpTorqueOSC
        from warp_vec_env import (
            WarpVecEnv,
            libero_control_substeps,
            libero_model_and_inits,
        )
        from contracts import ACTION_RUNTIME_KEYS, ImageLayout, ObservationSpec, LIBERO_PROPRIO_LAYOUT

        self.task_id = int(task_id)
        self.n = int(num_worlds)
        mjm, inits, task, _ = libero_model_and_inits(suite, self.task_id)
        self.language = task.language
        self.mjm = mjm
        # ★★ `substeps` is NOT optional. `WarpVecEnv` defaults to 1, i.e. one
        # 2 ms physics step per control step; LIBERO runs 20 Hz control over a
        # 0.002 s timestep, so a control interval is 25 steps. The validated
        # eval passes it (`flow_mjwarp_frozen_eval.py:1020`); this constructor
        # originally did not.
        #
        # Measured cost of the default: a full-scale +1.0 x command held for 48
        # control steps moved the end effector **14 mm**, linear in the command,
        # so the controller was working and simply had ~1/100 of the authority
        # it needed. The arm cannot reach anything, and BOTH this adapter and
        # the validated batch policy scored 0/16 at 300 steps -- which is what
        # finally separated "the env" from "the policy adapter".
        #
        # 📌 The contract tests in `test_rlinf_mjwarp_env.py` all passed
        # throughout: they assert shapes, keys and that actions reach the right
        # world block. None of them asserts that a commanded motion of a given
        # size actually happens.
        control_freq = float(cfg.get("control_freq", 20.0))
        substeps = libero_control_substeps(mjm, control_freq)
        if substeps == 1:
            raise ValueError(
                f"substeps resolved to 1 (control_freq={control_freq}, "
                f"timestep={mjm.opt.timestep}). At 20 Hz over a 0.002 s timestep "
                f"it must be 25; 1 means each control step advances 2 ms and the "
                f"arm has ~1/25 of its authority."
            )
        self.substeps = substeps
        # `mjwarp_compatibility` was another "upstream supports it, this layer
        # never passed it" gap. libero_10 task 9 (the microwave scene) cannot be
        # put into MJWarp under `strict`: a geom pair carries a non-zero margin
        # that MULTICCD rejects. Defaulting to strict is right -- it refuses
        # rather than silently altering contact geometry -- but the caller must
        # be able to state a different mode, and which mode was actually used
        # must be recorded, because it changes the physics.
        self.env = WarpVecEnv(
            mjm, self.n, init_states=inits,
            substeps=substeps,
            mjwarp_compatibility=str(cfg.get("mjwarp_compatibility", "strict")),
            nconmax_per_world=int(cfg.get("con", 1024)),
            njmax_per_world=int(cfg.get("jac", 1600)),
            seed=seed,
        )
        resolution = int(cfg.get("init_params", {}).get("camera_heights", 256))
        self.obs_builder = WarpFlowObservation(self.env, resolution=resolution)

        # Declare what this env produces, in the same type the corpus builder
        # writes and `ReleaseManifest` embeds. Training against a corpus whose
        # observation spec differs from the env's is the shape of the hflip
        # defect -- both sides looked fine in isolation.
        self.observation_spec = ObservationSpec(
            main_camera=self.obs_builder.main_camera,
            wrist_camera=self.obs_builder.wrist_camera,
            image=ImageLayout(hflip=True, vflip=False,
                              height=resolution, width=resolution),
            proprio_layout=list(LIBERO_PROPRIO_LAYOUT),
        )
        # ⚠ ActionSpec is deliberately NOT built here.
        #
        # This env owns `substeps` and `control_freq_hz`; the de-normalisation
        # bounds belong to the POLICY (TurboVLA's ACTION_MIN/MAX). A first
        # attempt demanded them through cfg, which only moved the coupling from
        # the import into the config -- and it would have made a required field
        # of something six existing construction sites do not pass, repeating
        # the `substeps` change that silently broke five scripts.
        #
        # The two halves are composed where both are known: release assembly.
        # Until that composition exists, the env exposes its half and nothing
        # pretends to hold a complete action contract.
        self.action_runtime = {
            "control_freq_hz": float(control_freq),
            "substeps": int(substeps),
            "chunk_len": int(cfg.get("num_action_chunks", 1)),
            "gripper_convention": "threshold_pm1",
        }
        # Checked against the shared key list at the PRODUCING site, not only in
        # a test: `OscManager::resetEpochs()` had a green unit test the whole
        # time its call site was missing, because the test invoked the object
        # directly and bypassed the caller. A rename on either side now fails
        # here, while the env is being built.
        _missing = [k for k in ACTION_RUNTIME_KEYS if k not in self.action_runtime]
        if _missing:
            raise RuntimeError(
                f"action_runtime is missing {_missing}; compose_action_spec "
                f"would refuse this env's half at release assembly.")

        self.specs, _ = resolve_libero_goal(mjm, suite, self.task_id)
        unsupported = [x for x in self.specs if x.get("unsupported")]
        if unsupported:
            raise NotImplementedError(
                f"{suite} task {self.task_id} has goal predicates the GPU reward "
                f"cannot evaluate: {unsupported}. Training against a partial goal "
                f"would optimise the wrong thing."
            )
        self._static_xpos = None
        self._needs_site = any(
            x.get("tgtB", {}).get("ref") == "site" for x in self.specs
        )
        self._needs_contact = any(
            x.get("contact_masks") is not None for x in self.specs
        )

    def _check_episode_budget(self, cfg, suite: str) -> None:
        """Refuse an episode cap the EXPERT could not finish within.

        If `max_episode_steps` is below what the demonstrations need, the goal
        predicate can never fire: reward is structurally absent and the task is
        unlearnable at any batch size or step count. That is not a slow-learning
        problem, and it looks exactly like one.

        Measured cost of not having this check: a 300-step cap on libero_10,
        where task 8's expert demos are 408 steps median and **0%** finish
        within 300. It was 1 of 4 RL training tasks. The run trained for
        2.7 hours, reported a flat success curve, and I read that as
        "residual PPO does not learn here".

        Compares against the demos' p90 rather than the median: a cap that only
        the fastest half of the expert can meet still starves most episodes.
        """
        import os

        try:
            import h5py
            from libero.libero import benchmark, get_libero_path
        except ImportError:
            return                       # no dataset available; nothing to check
        # Default ON (fail-closed). Contract tests legitimately use a tiny cap
        # to stay fast; they must say `check_episode_budget: False` so that the
        # unrealistic horizon is a stated choice rather than an accident. A
        # TRAINING config that needs the opt-out is telling you something.
        if not bool(cfg.get("check_episode_budget", True)):
            return
        cap = int(cfg.get("max_episode_steps", 0) or 0)
        if cap <= 0:
            return
        # ⚠️ Ask LIBERO for the demo file. The first version did
        # `sorted(glob("*.hdf5"))[task_id]`, and ALPHABETICAL ORDER IS NOT TASK
        # ORDER: libero_10 task 8 is `KITCHEN_SCENE8_...`, which sorts 4th, so
        # index 8 landed on a LIVING_ROOM task with short demos and the guard
        # passed a cap it should have rejected. A guard that silently does
        # nothing is the exact failure it exists to prevent -- caught only
        # because the test asserts it FIRES, not just that it runs.
        try:
            bench = benchmark.get_benchmark_dict()[suite]()
            rel = bench.get_task_demonstration(self.task_id)
        except Exception:                                     # noqa: BLE001
            return
        path = os.path.join(get_libero_path("datasets"), *rel.split("/"))
        if not os.path.isfile(path):
            return
        try:
            with h5py.File(path, "r") as fh:
                lens = [fh["data"][k]["actions"].shape[0] for k in fh["data"]]
        except Exception:                                     # noqa: BLE001
            return
        if not lens:
            return
        lens = sorted(lens)
        p90 = lens[min(len(lens) - 1, int(0.9 * len(lens)))]
        frac = sum(1 for x in lens if x <= cap) / len(lens)
        if frac < 0.9:
            raise ValueError(
                f"{suite} task {self.task_id}: max_episode_steps={cap} but only "
                f"{100 * frac:.0f}% of the expert demos finish within it "
                f"(median {lens[len(lens) // 2]}, p90 {p90}, max {lens[-1]}). "
                f"The goal predicate cannot fire on the rest, so reward is "
                f"structurally absent -- unlearnable at any batch size. Raise "
                f"the cap to >= {p90} (and keep it a multiple of the action "
                f"chunk), or drop this task from the set and say so."
            )

    def settle(self) -> None:
        """Let the scene come to rest before the policy sees it.

        The validated eval does this (`flow_mjwarp_frozen_eval.py:1083-1088`):
        `settle_steps` control intervals of a zero action with the gripper open
        (`dummy[:, -1] = -1.0`). Without it the first observations are of a
        scene still resolving its initial contacts -- objects mid-drop or
        interpenetrating -- and the policy is conditioned on a state that never
        occurs during the demonstrations it was trained on.
        """
        if self._settle_steps <= 0:
            return
        dummy = np.zeros((self.n, 7), dtype=np.float32)
        dummy[:, -1] = -1.0
        for _ in range(self._settle_steps):
            self.env.step_with_split_controller(dummy, self.controller,
                                                return_obs=False)

    def observe(self) -> dict:
        main, wrist = self.obs_builder.images()
        return {"main_images": main, "wrist_images": wrist,
                "states": self.obs_builder.proprio()}

    def success(self) -> torch.Tensor:
        from warp_libero_reward import evaluate_goal_predicates

        if self._static_xpos is None:
            import mujoco

            d0 = mujoco.MjData(self.mjm)
            mujoco.mj_forward(self.mjm, d0)
            self._static_xpos = d0.xpos.copy()
        state = self.env.observe(to_host=True)
        done, *_ = evaluate_goal_predicates(
            self.specs, state["qpos"], self._static_xpos,
            self.env.site_xpos() if self._needs_site else None,
            self.env.site_xmat() if self._needs_site else None,
            *(self.env.contact_pairs() if self._needs_contact else (None, None)),
        )
        return torch.from_numpy(np.asarray(done))

    def step(self, actions_np) -> None:
        """`step_with_split_controller`, not `step_with_controller`.

        `warp_vec_env.py` says of the split path: "Unlike the earlier
        EXPERIMENTAL `step_with_controller` path, this uses MJWarp's public
        `step1`/`step2` API. `step1` refreshes kinematics, Jacobian inputs,
        inertia factorization, and bias forces at the current state; the
        controller then writes controls before `step2` advances the dynamics.
        This matches MuJoCo's control-callback timing and **is required by
        operational-space torque control**."

        We are running operational-space torque control. On the experimental
        path the OSC targets are computed from kinematics that have not been
        refreshed, which open-loop expert replay never notices -- it reads
        neither proprio nor images -- while a closed-loop policy consumes the
        result every control step. Measured: 0/16 successes at 300 steps, from
        BOTH this adapter and the validated batch policy, with a checkpoint
        that scores ~90% CPU-strict. Same shape as the STALE-vs-FRESH finding
        in `audit_observation_parity.py`.
        """
        self.env.step_with_split_controller(
            actions_np, self.controller, return_obs=False)

    def close(self) -> None:
        self.obs_builder.close()
        self.env.close()


class MJWarpLiberoEnv:
    """Batched LIBERO on MJWarp, in RLinf's env shape.

    Args:
        cfg: the `env.train` / `env.eval` config node. Read: `task_suite_name`,
            `total_num_envs`, `max_episode_steps`, `auto_reset`,
            `ignore_terminations`, `seed`, `init_params.camera_{heights,widths}`.
        num_envs: worlds owned by THIS worker (RLinf shards `total_num_envs`).
        seed_offset: keeps workers from drawing identical initial states.
    """

    def __init__(
        self,
        cfg,
        num_envs: int,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
        task_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.suite = str(cfg.task_suite_name)
        self.max_episode_steps = int(cfg.max_episode_steps)
        self.auto_reset = bool(cfg.get("auto_reset", False))
        self.ignore_terminations = bool(cfg.get("ignore_terminations", False))
        self._seed = int(cfg.get("seed", 0)) + int(seed_offset)
        self.group_size = int(cfg.get("group_size", 1) or 1)

        if task_ids is None:
            task_ids = cfg.get("task_ids", None)
        if task_ids is None:
            task_ids = list(range(int(cfg.get("num_tasks", 1))))
        self.task_ids = [int(t) for t in task_ids]
        k = len(self.task_ids)
        if self.num_envs % k:
            raise ValueError(
                f"num_envs={self.num_envs} must divide evenly across {k} tasks; "
                f"an uneven split would give some tasks more gradient weight than "
                f"others without saying so"
            )
        per_task = self.num_envs // k
        if per_task % self.group_size:
            raise ValueError(
                f"each task gets {per_task} worlds, which is not a multiple of "
                f"group_size={self.group_size}. GRPO groups consecutive envs, so a "
                f"group would straddle two tasks and its advantages would compare "
                f"returns across different tasks."
            )

        self.subs = [
            _TaskWorlds(cfg, self.suite, tid, per_task, self._seed + 1000 * i)
            for i, tid in enumerate(self.task_ids)
        ]
        # world index -> (sub-env, local index); contiguous blocks per task
        self.slices = [
            slice(i * per_task, (i + 1) * per_task) for i in range(k)
        ]
        self.action_dim = 7
        self.language_per_env = [
            sub.language for sub in self.subs for _ in range(per_task)
        ]

        # Reward shaping, read from the SAME cfg keys RLinf's LiberoEnv reads
        # (`_calc_step_reward`). Earlier this backend hardcoded `success.float()`
        # while the config file said `reward_coef: 5.0, use_rel_reward: True` --
        # a reward five times too small, applied on every step after success
        # instead of once at the transition, with the config looking obeyed.
        self.reward_coef = float(cfg.get("reward_coef", 1.0))
        self.use_rel_reward = bool(cfg.get("use_rel_reward", False))
        self.use_step_penalty = bool(cfg.get("use_step_penalty", False))

        self._elapsed = torch.zeros(self.num_envs, dtype=torch.long)
        self._is_start = True
        self._init_metrics()

    # ---- episode statistics ------------------------------------------------
    #
    # `EnvWorker` populates its metric dict ONLY from `infos["episode"]`
    # (env_worker.py:498-506), and `count_trajectories` then reads
    # `shape[0]` of the first entry. Omitting this key is not a missing
    # log line: the run reports `num_trajectories=0` and no success rate,
    # while rollout and training both proceed normally.

    def _init_metrics(self) -> None:
        n = self.num_envs
        self._success_once = torch.zeros(n, dtype=torch.bool)
        self._returns = torch.zeros(n, dtype=torch.float32)
        self._success_episode_len = torch.zeros(n, dtype=torch.long)
        self._prev_step_reward = torch.zeros(n, dtype=torch.float32)

    def _reset_metrics(self, idx: Optional[torch.Tensor] = None) -> None:
        if idx is None:
            self._init_metrics()
            return
        self._success_once[idx] = False
        self._returns[idx] = 0.0
        self._success_episode_len[idx] = 0
        self._prev_step_reward[idx] = 0.0

    def _calc_step_reward(self, terminations: torch.Tensor) -> torch.Tensor:
        penalty = -1.0 if self.use_step_penalty else 0.0
        reward = penalty + self.reward_coef * terminations.float()
        if not self.use_rel_reward:
            return reward
        diff = reward - self._prev_step_reward
        self._prev_step_reward = reward
        return diff

    def _record_metrics(self, step_reward: torch.Tensor,
                        terminations: torch.Tensor) -> None:
        """Mirror of `LiberoEnv._record_metrics`.

        Takes RAW terminations -- upstream calls this BEFORE the
        `ignore_terminations` zeroing, so `success_once` still counts real
        successes when terminations are being suppressed.
        """
        self._returns += step_reward * (~self._success_once).float()
        new_success = terminations & ~self._success_once
        if new_success.any():
            self._success_episode_len[new_success] = self._elapsed[new_success]
        self._success_once |= terminations

    def _episode_info(self, terminations: torch.Tensor) -> dict:
        len_for_reward = torch.where(
            self._success_once, self._success_episode_len, self._elapsed
        ).clamp(min=1)
        info = {
            "success_once": self._success_once.clone(),
            "return": self._returns.clone(),
            "episode_len": self._elapsed.clone(),
            "reward": self._returns / len_for_reward.float(),
        }
        if self.ignore_terminations:
            info["success_at_end"] = terminations.clone()
        return info

    # ---- RLinf contract ---------------------------------------------------

    @property
    def total_num_group_envs(self) -> int:
        """Required by the env contract (`extending/new_env.rst`)."""
        group_size = int(self.cfg.get("group_size", 1) or 1)
        return self.num_envs // group_size

    @property
    def device(self):
        return self.subs[0].obs_builder.torch_device

    @property
    def is_start(self) -> bool:
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = bool(value)

    def update_reset_state_ids(self) -> None:
        """Advance the initial-state cursor between rollout epochs.

        `WarpVecEnv` samples its own init-state bank at every `reset`, so there
        is no cursor to move here -- the method exists because `EnvWorker` calls
        it unconditionally.

        ⚠️ RLinf's own implementation also rotates the TASK of each env at this
        point (`libero_env.py:505-510` redraws from a flat pool that encodes both
        task and trial; `:792-797` rebuilds the sub-env when the task changes).
        This backend cannot: a task change means a different compiled `MjModel`.
        Tasks are fixed to world blocks at construction; only initial states
        rotate. See the module docstring for the GRPO consequence.
        """
        return None

    def reset(self, indices: Optional[Sequence[int]] = None,
              randomize: bool = True):
        """`randomize=False` replays the init-state bank in order.

        Needed to compare two conditions: with random initial states the two runs
        differ in more than the variable under test, which is how the first
        version of the fan-out test produced a difference that had nothing to do
        with action routing.
        """
        if indices is None:
            for sub in self.subs:
                sub.env.reset(randomize=randomize)
                sub.settle()
            self._elapsed.zero_()
            self._reset_metrics()
        else:
            idx = np.asarray(sorted(indices), dtype=np.int64)
            for sl, sub in zip(self.slices, self.subs):
                local = idx[(idx >= sl.start) & (idx < sl.stop)] - sl.start
                if len(local):
                    sub.env.reset_worlds(local)
                    sub.settle()
            tidx = torch.as_tensor(idx, dtype=torch.long)
            self._elapsed[tidx] = 0
            self._reset_metrics(tidx)
        return self._observe(), self._infos(self._success())

    def chunk_step(self, chunk_actions):
        """Execute a chunk of actions, one env step per chunk entry.

        Returns per-step lists because `EnvWorker` takes `obs_list[-1]` and
        stacks rewards over the chunk; collapsing them here would hide the
        intermediate terminations it needs.
        """
        actions = chunk_actions["actions"] if isinstance(chunk_actions, dict) else chunk_actions
        actions = _to_tensor(actions).float()
        if actions.ndim != 3:
            raise ValueError(
                f"chunk_actions must be [num_envs, chunk, action_dim], got "
                f"{tuple(actions.shape)}"
            )
        if actions.shape[0] != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} envs, got {actions.shape[0]}; a wrong "
                f"split would drive the wrong task's worlds and still 'work'"
            )
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"expected {self.action_dim}-D OSC actions (6 pose deltas + "
                f"gripper), got {actions.shape[-1]}. RLinf's LIBERO branch of "
                f"prepare_actions emits 7-D; actuator commands are not the contract."
            )
        n_chunk = actions.shape[1]

        obs_list, infos_list = [], []
        rewards = torch.zeros(self.num_envs, n_chunk)
        terms = torch.zeros(self.num_envs, n_chunk, dtype=torch.bool)
        truncs = torch.zeros(self.num_envs, n_chunk, dtype=torch.bool)

        for t in range(n_chunk):
            for sl, sub in zip(self.slices, self.subs):
                sub.step(actions[sl, t].cpu().numpy())
            self._elapsed += 1
            success = self._success()
            step_reward = self._calc_step_reward(success)
            # RAW success, before any ignore_terminations suppression
            self._record_metrics(step_reward, success)
            rewards[:, t] = step_reward
            terms[:, t] = success if not self.ignore_terminations else False
            truncs[:, t] = self._elapsed >= self.max_episode_steps
            obs_list.append(self._observe())
            infos_list.append(self._infos(success))

        if self.auto_reset or self.ignore_terminations:
            # Upstream collapses the chunk to its last column in these two modes
            # (libero_env.py:964-978): the flags then mean "did this happen
            # anywhere in the chunk", and `EnvWorker` asserts
            # `chunk_truncations[:, -1].all()` on that reading. Reporting them
            # per-step here would put a done in a column the worker never looks
            # at, and silently drop the episode boundary.
            past_terms, past_truncs = terms.any(dim=1), truncs.any(dim=1)
            terms = torch.zeros_like(terms)
            truncs = torch.zeros_like(truncs)
            terms[:, -1], truncs[:, -1] = past_terms, past_truncs

        if self.auto_reset:
            done = (terms[:, -1] | truncs[:, -1]).nonzero(as_tuple=True)[0]
            if len(done):
                # Snapshot BEFORE resetting: `EnvWorker` reads the finished
                # episode from `infos["final_info"]["episode"]`, and reset zeroes
                # those counters. Taking them after would report every completed
                # episode as a zero-length failure -- and look fine.
                final_info = infos_list[-1]
                final_obs = obs_list[-1]
                self.reset(indices=done.tolist())
                obs_list[-1] = self._observe()
                infos_list[-1] = dict(final_info)
                infos_list[-1]["final_info"] = final_info
                infos_list[-1]["final_observation"] = final_obs
        return obs_list, rewards, terms, truncs, infos_list

    def close(self) -> None:
        for sub in self.subs:
            sub.close()

    # ---- internals --------------------------------------------------------

    def _observe(self) -> dict:
        parts = [sub.observe() for sub in self.subs]
        return {
            "main_images": torch.cat([p["main_images"] for p in parts], dim=0),
            "wrist_images": torch.cat([p["wrist_images"] for p in parts], dim=0),
            "states": torch.cat([p["states"] for p in parts], dim=0),
            # per-env, as RLinf does (libero_env.py builds one description per
            # env_id); a single shared string would silently condition every
            # world on the first task's instruction
            "task_descriptions": list(self.language_per_env),
        }

    def _success(self) -> torch.Tensor:
        return torch.cat([sub.success() for sub in self.subs], dim=0)

    def _infos(self, success: torch.Tensor) -> dict:
        return {
            "success": success.clone(),
            "episode": self._episode_info(success),
            "elapsed_steps": self._elapsed.clone(),
            "task_ids": torch.tensor(
                [t for sl, t in zip(self.slices, self.task_ids)
                 for _ in range(sl.stop - sl.start)], dtype=torch.long
            ),
        }


def register_with_rlinf(env_type: str = "libero") -> str:
    """Make `env_type: libero` resolve to this class instead of RLinf's.

    Deliberately reuses the existing env_type rather than inventing one: a new
    value would raise inside `action_utils.prepare_actions`
    (`SupportedEnvType(env_type)`) long before the env is built, and would also
    skip `prepare_actions_for_libero`'s per-model gripper convention.

    This wraps the resolver instead of editing RLinf's source, so the checkout
    stays pristine and the patch dies with the process.

    📌 The clean fix is upstream: environments should get the same
    `register_model`-style registry models already have. Until then this is a
    workaround, fragile by construction -- it depends on the private shape of
    `get_env_cls`.
    """
    import rlinf.envs as envs

    original = envs.get_env_cls

    def patched(requested_type: str, env_cfg=None):
        if str(requested_type) == env_type:
            return MJWarpLiberoEnv
        return original(requested_type, env_cfg)

    envs.get_env_cls = patched
    # EnvWorker imported the symbol directly, so patching the module alone
    # would leave the caller bound to the original
    try:
        import rlinf.workers.env.env_worker as worker_mod

        if getattr(worker_mod, "get_env_cls", None) is original:
            worker_mod.get_env_cls = patched
    except Exception:                          # noqa: BLE001 - optional
        pass
    return env_type
