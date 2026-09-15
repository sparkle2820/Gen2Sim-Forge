#!/usr/bin/env python3
"""The batched MJWarp LIBERO environment -- this pipeline's env.

📌 Named `rlinf_mjwarp_env.py` until 2026-09-04, which had it backwards: the
class is `MJWarpLiberoEnv` and RLinf appears in exactly one place, the optional
`register_with_rlinf()` helper at the bottom of this file. Nothing else here
imports RLinf, and `warp_vec_env`, `openvla_oft_policy` and the whole
`experiments/` tree use this env without it. A module named after a consumer it
does not depend on reads as "this only exists for RLinf" -- which is how the
repo came to look like a set of scripts for running RLinf.

The comparison that motivated it still stands: RLinf's own LIBERO environment
is `multiprocessing` + `SubprocVectorEnv`, one CPU process per env each holding
an `OffScreenRenderEnv`. That is the thing this pipeline exists to replace --
MJWarp runs 384 worlds of physics *and* rendering on one GPU.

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

## Multi-task and multi-suite: K sub-environments, one per task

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

from osc_mass_solve import MassMatrixSolveError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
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

    ★★ 2026-08-20: the MECHANISM above is superseded, the TASK LIST is not.
    MJWarp does not mis-handle `mjLIGHT_DIRECTIONAL`; `L = -light_dir` matches
    MuJoCo, and negating the direction moves both engines identically. What
    differs is WHERE THE CLAMP GOES:

        MuJoCo (fixed-function GL)   min(sum light, 1) * base_color + specular
        MJWarp (as shipped)          min(base_color * sum light + specular, 1)

    Identical wherever `sum light <= 1`, which is why 36 of 40 tasks were never
    affected. The directional light matters only because it is a THIRD light,
    diffuse 0.8, aimed straight down (0,0,-1) at a tabletop whose normal is
    straight up -- `ndotl == 1`, so it is what pushes the sum past 1 and blows
    the table out to pure white. Measured on t8 `table_visual`: MuJoCo sits at
    198 for every light scale from 0.6 to 2.0 (clamped, then modulated by the
    wood texture) and is exactly linear below; MJWarp is linear until it hits
    255. `mjwarp_gl_clamp.py` carries the sweep and the fix.

    ⚠️ Read the whole-image MAE quoted above with care: on these four tasks
    **87% of the total absolute error sat on one geom, `table_visual`**, which
    covers 41-57% of the frame. The object-region MAE was 17.8-30.8 against
    7.0-13.2 on the healthy tasks -- a real gap, but 2-3x, not 8x.

    With `WarpFlowObservation(gl_clamp_order=True)` these four measure 6.45-8.22
    whole-image and the other 36 are unchanged. That flag is **off by default**
    (`MJWARP_GL_CLAMP_ORDER=1` turns it on) -- see the note at its definition
    for why the rollout was left to a deliberate act. Until it is on, the
    numbers here are still the ones to distrust. Keep this list either way: it
    names the only
    tasks whose shading can leave the regime where the two engines agree, which
    is what a corpus builder or eval harness wants to know.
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


def apply_solver_override(mjm, requested: str) -> tuple[int, int]:
    """Apply one explicit, benchmark-wide MuJoCo solver policy.

    ``benchmark`` is the conservative default: preserve the solver declared by
    the source MJCF.  ``cg`` and ``newton`` are global experiment arms applied
    uniformly to every registered task.  Task names/IDs deliberately never
    enter this seam; a solver choice that only fixes a hand-picked task cannot
    become a reusable RL training contract.
    """
    import mujoco

    mode = str(requested).strip().lower()
    original = int(mjm.opt.solver)
    if mode in {"", "benchmark", "inherit"}:
        effective = original
    elif mode == "cg":
        effective = int(mujoco.mjtSolver.mjSOL_CG)
    elif mode == "newton":
        effective = int(mujoco.mjtSolver.mjSOL_NEWTON)
    else:
        raise ValueError(
            "physics_solver must be one of benchmark, cg, or newton; "
            f"got {requested!r}"
        )
    mjm.opt.solver = effective
    return original, effective


def apply_newton_pivot_floor(mjm, effective_solver: int, cfg) -> dict:
    """Install the qualified NEWTON repair before MJWarp compiles the model.

    The switch is benchmark-wide and defaults ON for every NEWTON model. A
    diagnostic may explicitly set ``newton_pivot_floor: false`` to reproduce
    upstream #1415, but that choice travels in the config and is printed.
    Non-NEWTON models do not import or install the patch.
    """
    import mujoco

    requested = bool(cfg.get("newton_pivot_floor", True))
    if effective_solver != int(mujoco.mjtSolver.mjSOL_NEWTON):
        return {
            "status": "NOT_APPLICABLE",
            "requested": requested,
            "reason": "effective solver is not NEWTON",
        }
    if not requested:
        return {
            "status": "DISABLED_EXPLICITLY",
            "requested": False,
            "reason": "diagnostic upstream-reproduction arm",
        }

    import mjwarp_newton_pivot_floor

    result = mjwarp_newton_pivot_floor.install_for_model(mjm)

    # MJWarp 3.13 sizes the convex-narrowphase launch through an occupancy
    # query that raises on the first process to need a given CCD variant. It is
    # unrelated to the pivot floor but shares its requirement -- install before
    # the first kernel is compiled -- so it is installed from the same seam.
    import mjwarp_ccd_kernel_cache_guard

    try:
        ccd = mjwarp_ccd_kernel_cache_guard.install()
    except RuntimeError as exc:  # upstream drifted; the defect may be gone
        ccd = {"installed": False, "reason": str(exc).split(":")[0]}
    return {"requested": True, "ccd_kernel_cache_guard": ccd, **result}


class _TaskWorlds:
    """One task's slice of the batch: its own MJWarp model, observer, reward.

    Separate from `MJWarpLiberoEnv` because the MJWarp constraint lives exactly
    here -- one compiled `MjModel` per instance, shared by its worlds. Keeping it
    as its own object makes the K-way partition explicit instead of hiding it in
    parallel arrays.
    """

    def __init__(self, cfg, suite: str, task_id: int, num_worlds: int, seed: int,
                 sweep_offset: int = 0, sweep_stride: int = 0):
        from warp_flow_observation import WarpFlowObservation
        from warp_libero_reward import resolve_libero_goal
        from warp_torque_osc import WarpTorqueOSC
        from warp_vec_env import (
            WarpVecEnv,
            libero_control_substeps,
            libero_model_and_inits,
        )
        from contracts import ACTION_RUNTIME_KEYS, ImageLayout, ObservationSpec, LIBERO_PROPRIO_LAYOUT

        self.suite = str(suite)
        self.task_id = int(task_id)
        self.n = int(num_worlds)
        # Both of the following were DECLARED AND NEVER CALLED.
        #
        # `_check_episode_budget` documents its own failure mode -- "a guard
        # that silently does nothing is the exact failure it exists to prevent"
        # -- and was doing precisely that one level up, because no call site
        # existed. Its test caught it: `DID NOT RAISE`, with every input it
        # needs present (libero_10 task 8: 0% of 50 demos finish within 300).
        #
        # Called BEFORE `libero_model_and_inits`: an unlearnable cap should be
        # refused in milliseconds, not after the MJWarp model compiles.
        self._check_episode_budget(cfg, suite)
        mjm, inits, task, _ = libero_model_and_inits(suite, self.task_id)
        requested_solver = str(cfg.get("physics_solver", "benchmark"))
        original_solver, effective_solver = apply_solver_override(
            mjm, requested_solver
        )
        import mujoco
        solver_names = {
            int(mujoco.mjtSolver.mjSOL_CG): "CG",
            int(mujoco.mjtSolver.mjSOL_NEWTON): "NEWTON",
        }
        self.newton_pivot_floor = apply_newton_pivot_floor(
            mjm, effective_solver, cfg
        )
        print(
            "[mjwarp-env] "
            f"physics_solver={solver_names.get(effective_solver, effective_solver)} "
            f"source={'benchmark' if requested_solver.lower() in {'', 'benchmark', 'inherit'} else 'override'} "
            f"original={solver_names.get(original_solver, original_solver)} "
            f"newton_pivot_floor={self.newton_pivot_floor['status']} "
            f"task={suite}:{self.task_id}",
            flush=True,
        )
        # Read this from the model we already own.  Calling
        # `directional_light_task_ids(suite)` here scans and loads every task
        # in the benchmark once per sub-environment, turning K registered
        # tasks into K^2 XML/model loads before the first rollout.  The flag is
        # a property of this exact compiled model, so a registry-wide trainer
        # must not rediscover it through a suite-wide side channel.
        self.has_directional_light = bool(
            (np.asarray(mjm.light_type) == 1).any()
        )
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
        # 📌 The contract tests in `test_mjwarp_libero_env.py` all passed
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
            sweep_offset=sweep_offset,
            sweep_stride=sweep_stride,
        )
        resolution = int(cfg.get("init_params", {}).get("camera_heights", 256))
        # ⚠ Restored 2026-08-17. A slice-based edit ("find two markers, delete
        # everything between") removed this line along with the block it was
        # meant to remove. Nothing caught it: `py_compile` passes, the unit
        # tests pass, and a missing attribute only surfaces at runtime -- the
        # RL launch died at step 0 on `'_TaskWorlds' object has no attribute
        # 'controller'`. Both `settle()` and the real step path need it.
        # WarpTorqueOSC, matching the step path this class actually uses.
        #
        # ⚠ Restoring this took three wrong attempts, all from the same mistake:
        # copying an older revision instead of reading what the current code
        # needs. 007bd78 had `WarpOSCAdapter` because it called
        # `step_with_controller`, which drives `begin_action`/`substep_targets`.
        # `step()` here calls `step_with_split_controller`, which needs
        # `substep_controls` -- and only `WarpTorqueOSC` implements that.
        # The old comment saying "adapter, not TorqueOSC" was true for the old
        # step path and is the opposite of true for this one.
        #
        # ⚠ `matrix_damping` was missing here entirely, silently falling back to
        # `WarpTorqueOSC`'s own default of `0.0` -- the *unvalidated* "public
        # runner default" per `docs/04`'s fixed experiment contract, which
        # explicitly documents the production value as `1e-4` ("正式 run 用
        # 1e-4；公共 runner 默认 0.0，改值必须重过专家门与长稳门") and is the
        # default `flow_mjwarp_frozen_eval.py` (the validated eval this class's
        # own `settle_steps` default is borrowed from two lines below) actually
        # runs with. Zero damping means no regularization on the operational-
        # space inertia inverse near ill-conditioned/near-singular configs --
        # exactly the fine-motor precision a tight multi-object cluster needs.
        # Measured: libero_10/t0, ordered_state_index 0, gripper closed to
        # 3 mm of orange_juice and stayed stuck there for ~14 s (chunks 7-31 of
        # 44) without completing a grasp -- classic underdamped-controller
        # symptom, not a wrong-object/vision confusion. See
        # ~/Desktop/notes/mjwarp_contact_jitter_20260828/newton_regularization/
        # osc_matrix_damping_fix_20260828/ for the full trace.
        self.controller = WarpTorqueOSC(
            self.env,
            matrix_damping=float(cfg.get("osc_matrix_damping", 1e-4)),
            diagnostic_context=f"{suite} task={self.task_id}",
        )

        self.obs_builder = WarpFlowObservation(self.env, resolution=resolution)

        # ⚠ `settle()` read this and nothing ever assigned it -- I added the
        # method in this session and shipped it, so every `reset()` raised
        # `AttributeError: '_TaskWorlds' object has no attribute '_settle_steps'`
        # and the RL run died at step 0. The default is not invented: it is the
        # validated eval's own value (`flow_mjwarp_frozen_eval.py`,
        # `--settle_steps` default 10), which is what the docstring points at.
        self._settle_steps = int(cfg.get("settle_steps", 10))
        if self._settle_steps < 0:
            raise ValueError(f"settle_steps must be >= 0, got {self._settle_steps}")

        # Domain randomisation. Seeded from this env's seed so a run is
        # reproducible, and separate from the physics generator so turning
        # jitter on does not shift the physics stream -- otherwise an A/B of
        # "jitter on vs off" would also be an A/B of different rollouts.
        from domain_randomization import from_config as _dr_from_config
        self._jitter = _dr_from_config(cfg)
        self._jitter_gen = None
        if self._jitter.enabled:
            import torch as _torch
            self._jitter_gen = _torch.Generator(device=self.obs_builder.torch_device)
            self._jitter_gen.manual_seed(int(seed) + 0x5EED)
            print(f"[mjwarp-env] domain randomisation ON: {self._jitter.describe()}",
                  flush=True)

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
        self._predicate_progress = None
        self._substep_failures_reported = 0
        if str(cfg.get("reward_mode", "sparse")) == "predicate_progress":
            from predicate_progress import (
                NormalizedPredicateProgress,
                infer_predicate_dependencies,
            )

            self._predicate_progress = NormalizedPredicateProgress(
                len(self.specs),
                dependencies=infer_predicate_dependencies(self.specs),
                gamma=float(cfg.get("predicate_progress_gamma", 0.99)),
                coefficient=float(cfg.get("predicate_progress_coef", 1.0)),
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

    def settle(self, only=None) -> None:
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

        # `only` 给定时，只有这些 world 该被沉降。
        #
        # MJWarp 是批处理的：`mjw.step` 推进**所有** world，没有「只推进其中几个」的
        # 接口。原来的 `_reset_indices()` 调用无参数 `settle()`，于是一个 world 因
        # 发散被 guard 重置时，同 block 的健康 world 也被偷偷推进 `_settle_steps` 个
        # 零动作控制步 —— 而这些步不进 `_elapsed`、不进 reward、不进 trajectory。
        # 实测 peer world 的 qpos 被推进 1.4e-2。任何 guard 触发过的跑因此都不是
        # 严格受控实验。
        #
        # 旧测试 `test_partial_reset_only_touches_the_named_worlds` 一直是绿的，
        # 因为它只查 `_elapsed` —— 而 `_elapsed` 恰恰是唯一没被污染的量
        # （由 `_reset_indices` 显式维护）。查的是那个不会变的字段。
        #
        # 所以只能：快照其余 world → 全体沉降 → 把其余 world 还原回去。
        keep = None
        if only is not None:
            sel = np.asarray(only, dtype=np.int64).ravel()
            keep = np.setdiff1d(np.arange(self.n, dtype=np.int64), sel)
        snap = ctl_snap = None
        if keep is not None and keep.size:
            snap = self.env.snapshot_worlds(keep)
            # 控制器的 per-world 状态同样会被 dummy 动作改写，必须一起还原。
            kt = torch.as_tensor(keep, dtype=torch.long,
                                 device=self.controller._gripper_command.device)
            ctl_snap = (kt,
                        self.controller._gripper_command.index_select(0, kt).clone(),
                        self.controller._initial_arm_qpos.index_select(0, kt).clone())

        dummy = np.zeros((self.n, 7), dtype=np.float32)
        dummy[:, -1] = -1.0
        for _ in range(self._settle_steps):
            self.env.step_with_split_controller(dummy, self.controller,
                                                return_obs=False)

        if snap is not None:
            self.env.restore_worlds(snap, keep)
            kt, grip, nsref = ctl_snap
            self.controller._gripper_command.index_copy_(0, kt, grip)
            self.controller._initial_arm_qpos.index_copy_(0, kt, nsref)

    def observe(self) -> dict:
        main, wrist = self.obs_builder.images()
        # Photometric jitter, off unless the config asks for it. Applied HERE --
        # on the way out of the env -- so the policy, the replay buffer and any
        # logging all see the same perturbed image. Applying it inside the
        # policy adapter instead would leave the recorded observation and the
        # trained-on observation different, which is the shape of defect this
        # pipeline keeps paying for.
        main = self._jitter.apply(main, generator=self._jitter_gen)
        wrist = self._jitter.apply(wrist, generator=self._jitter_gen)
        return {"main_images": main, "wrist_images": wrist,
                "states": self.obs_builder.proprio()}

    def predicate_measurements(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-world, per-predicate truth and gap from one state snapshot."""
        from warp_libero_reward import evaluate_goal_predicates

        if self._static_xpos is None:
            import mujoco

            d0 = mujoco.MjData(self.mjm)
            mujoco.mj_forward(self.mjm, d0)
            self._static_xpos = d0.xpos.copy()
        state = self.env.observe(to_host=True)
        site_xpos = self.env.site_xpos() if self._needs_site else None
        site_xmat = self.env.site_xmat() if self._needs_site else None
        contact_world, contact_geom = (
            self.env.contact_pairs() if self._needs_contact else (None, None)
        )
        truths, gaps = [], []
        for spec in self.specs:
            done, xy, z, articulation = evaluate_goal_predicates(
                [spec], state["qpos"], self._static_xpos,
                site_xpos, site_xmat, contact_world, contact_geom,
            )
            truths.append(np.asarray(done, dtype=bool))
            gap = articulation if spec["pred"] in (
                "open", "close", "turnon", "turnoff"
            ) else (xy + z)
            gaps.append(np.asarray(gap, dtype=np.float32))
        return np.stack(truths, axis=1), np.stack(gaps, axis=1)

    def reset_predicate_progress(self, indices=None) -> None:
        if self._predicate_progress is None:
            return
        done, gap = self.predicate_measurements()
        self._predicate_progress.reset(done, gap, indices=indices)

    def success_and_progress(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        done, gap = self.predicate_measurements()
        success = done.all(axis=1)
        if self._predicate_progress is None:
            zeros = np.zeros(self.n, dtype=np.float32)
            return (
                torch.from_numpy(success), torch.from_numpy(zeros),
                torch.from_numpy(zeros.copy()),
            )
        dense, potential = self._predicate_progress.step(done, gap)
        return (
            torch.from_numpy(success), torch.from_numpy(dense),
            torch.from_numpy(potential),
        )

    def success(self) -> torch.Tensor:
        done, _ = self.predicate_measurements()
        return torch.from_numpy(done.all(axis=1))

    def step(self, actions_np) -> tuple[int, ...]:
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
        try:
            self.env.step_with_split_controller(
                actions_np, self.controller, return_obs=False)
        except MassMatrixSolveError as exc:
            # A finite singular mass matrix is a model/controller contract
            # failure and must remain fatal.  A non-finite matrix is the
            # mid-control-step version of the divergence the outer env guard
            # already owns; return its world ids before the next OSC solve can
            # crash the entire Ray job.
            if not exc.nonfinite or not exc.worlds:
                raise
            if self._substep_failures_reported < 8:
                self._substep_failures_reported += 1
                state = self.env.observe(to_host=True)
                qpos = np.asarray(state["qpos"])[list(exc.worlds)]
                qvel = np.asarray(state["qvel"])[list(exc.worlds)]
                action = np.asarray(actions_np)[list(exc.worlds)]
                print(
                    "[osc-substep-nonfinite] "
                    f"context={self.suite} "
                    f"task={self.task_id} worlds={list(exc.worlds)} "
                    f"substep={self.controller._action_substep} "
                    f"action={action.tolist()} "
                    f"qpos_finite={np.isfinite(qpos).all(axis=1).tolist()} "
                    f"qvel_finite={np.isfinite(qvel).all(axis=1).tolist()}",
                    flush=True,
                )
            return exc.worlds
        return ()

    def close(self) -> None:
        self.obs_builder.close()
        self.env.close()


def resolve_reset_randomize(cfg, randomize=None) -> bool:
    """Decide whether `reset` draws random initial states, honouring the config.

    `use_fixed_reset_state_ids` and `use_ordered_reset_state_ids` were written
    into every generated env config by
    `compile_global_run.build_libero_env_config` and **read by nobody** -- this
    module never looked at them.  RLinf's `EnvWorker` calls `env.reset()` with no
    arguments, so every evaluation drew RANDOM initial states from the 50-state
    bank while its config and its result JSON described a fixed ordered sweep.
    The CPU comparator meanwhile consumes states 0..n-1 in order, so the "paired
    on the same initial states" claim under which the two sides were compared was
    never true.

    An explicit argument still wins -- the diagnostics depend on being able to
    force either mode.  `None` means "resolve from config", which is what makes
    the declared protocol the executed one.

    Pure so it is testable without a GPU.
    """
    if randomize is not None:
        return bool(randomize)
    fixed = bool(cfg.get("use_fixed_reset_state_ids", False))
    ordered = bool(cfg.get("use_ordered_reset_state_ids", False))
    return not (fixed or ordered)


class MJWarpLiberoEnv:
    """Batched LIBERO on MJWarp, in RLinf's env shape.

    Args:
        cfg: the `env.train` / `env.eval` config node. Read: `task_specs` or the
            legacy `task_suite_name` + `task_ids`,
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
        self.max_episode_steps = int(cfg.max_episode_steps)
        self.auto_reset = bool(cfg.get("auto_reset", False))
        self.ignore_terminations = bool(cfg.get("ignore_terminations", False))
        self._seed = int(cfg.get("seed", 0)) + int(seed_offset)
        self.group_size = int(cfg.get("group_size", 1) or 1)

        # Non-finite guard. On by default because the alternative is silent:
        # MJWarp deliberately ships without CPU MuJoCo's `mj_checkPos/Vel/Acc`
        # (upstream mujoco_warp#1307, closed as "an intentional design choice to
        # reduce overhead and expose potential future bugs"), so a world whose
        # state goes non-finite keeps integrating and its NaN flows straight into
        # the observation, the policy, and the batch -- with no warning anywhere.
        # We saw exactly that: `advantages_mean` NaN from step 27 on, no log line.
        #
        # Configurable so its cost and its firing rate can be measured; a guard
        # that cannot be switched off cannot be A/B'd against.
        self._nonfinite_guard = bool(cfg.get("nonfinite_guard", True))
        # DETECTION and HANDLING are separate switches, and they have to be.
        #
        # The run-level A/B (guard on vs off, "did a NaN appear") turned out to
        # be the wrong instrument: NaN shows up in roughly 3-4 of ~20 runs, so
        # separating a 20% rate from a 5% one needs tens of 4-hour runs. Worse,
        # turning the guard off to get a control arm ALSO turned off detection,
        # so that arm could not report whether divergence had even occurred --
        # a control that cannot measure the thing it is a control for.
        #
        # `detect_only` scans and counts every step but never resets, so
        # divergence becomes a COUNT (events per 1000 world-control steps) observable
        # in both arms. A count comparison needs far fewer runs than a binary.
        self._nonfinite_detect_only = bool(cfg.get("nonfinite_detect_only", False))
        self._nonfinite_hits = 0
        self._nonfinite_worlds = set()
        self._nonfinite_reported = 0
        # ONSETS are the comparable quantity across the two arms; `hits` is not.
        #
        # With handling on, a diverged world is reset and is finite again next
        # step, so it contributes one hit. With detect-only it is left diverged
        # and contributes a hit on EVERY subsequent step until the episode ends.
        # Comparing `hits` between the arms would therefore show the control arm
        # "diverging more", when all it measures is that nothing cleaned up.
        # An onset is a transition finite -> non-finite, which counts the event
        # once in both arms.
        self._nonfinite_onsets = 0
        self._prev_nonfinite = set()
        # Basis for the rate. Deliberately NOT `_elapsed`, which resets with the
        # episode; the emitted denominator is `_control_steps * num_envs`, so
        # changing global parallelism cannot manufacture a different rate.
        self._control_steps = 0
        # The summary CANNOT live only in `close()`: RLinf never calls it
        # (`grep -c '.close()'` over its env_worker.py is 0, and the runner has
        # no finalize path either). The detect-only arm therefore completed
        # 40/40 steps and emitted the onset rate exactly ZERO times -- the
        # instrument existed, ran nowhere, and its silence read as "nothing to
        # report". Same shape as the probe that sat in a file the run never
        # executes. So emit periodically as well. 0 disables.
        #
        # It also fixes the other blind spot: the per-event print is capped at
        # 40 lines, after which `onsets` stops being visible in the log even
        # though it keeps incrementing.
        self._nonfinite_summary_every = int(cfg.get("nonfinite_summary_every", 5000))
        # Worlds whose OBSERVATION went non-finite while qpos/qvel stayed clean.
        # The qpos/qvel scan is the right primary check and it is what actually
        # caught the one real divergence we have observed. But the critic is fed
        # main_images/wrist_images/states, so a NaN born in the raycaster or the
        # proprio math is invisible to it. PREVENTIVE: this has never been seen
        # in a real run. It is here so that if it ever happens it is reported
        # rather than silently feeding prev_values.
        self._nonfinite_obs_only = 0
        self._nonfinite_obs_reported = 0
        # A task block shares one compiled MJWarp model.  If one world becomes
        # non-finite during a control interval, the controller raises before
        # the remaining substeps run, so every peer in that block has advanced
        # only a fraction of the nominal interval.  Count the physical failure
        # separately from the worlds conservatively quarantined because their
        # control interval was incomplete.
        self._osc_substep_aborts = 0
        self._osc_quarantined_worlds = 0
        self._osc_quarantine_reported = 0

        configured_specs = cfg.get("task_specs", None)
        if configured_specs is not None:
            if task_ids is not None:
                raise ValueError(
                    "task_specs and constructor task_ids are mutually exclusive"
                )
            task_specs = []
            for row in configured_specs:
                try:
                    suite = str(row["suite"])
                    task_id = int(row["task_id"])
                    slot = int(row["training_task_slot"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "each task_specs row requires suite, task_id, and "
                        "training_task_slot"
                    ) from exc
                if not suite:
                    raise ValueError("task_specs suite must be non-empty")
                task_specs.append((suite, task_id, slot))
        else:
            suite = str(cfg.task_suite_name)
            if task_ids is None:
                task_ids = cfg.get("task_ids", None)
            if task_ids is None:
                task_ids = list(range(int(cfg.get("num_tasks", 1))))
            legacy_ids = [int(t) for t in task_ids]
            configured_slots = cfg.get("training_task_slots", None)
            if configured_slots is None:
                configured_slots = list(range(len(legacy_ids)))
            configured_slots = [int(slot) for slot in configured_slots]
            if len(configured_slots) != len(legacy_ids):
                raise ValueError(
                    "training_task_slots must contain one global slot for each "
                    f"task_id, got ids={legacy_ids} slots={configured_slots}"
                )
            task_specs = [
                (suite, task_id, slot)
                for task_id, slot in zip(legacy_ids, configured_slots)
            ]

        if not task_specs:
            raise ValueError("task registry must contain at least one task")
        identities = [(suite, task_id) for suite, task_id, _ in task_specs]
        if len(set(identities)) != len(identities):
            raise ValueError(f"duplicate suite/task identity in task_specs: {identities}")
        configured_slots = [slot for _, _, slot in task_specs]
        if len(set(configured_slots)) != len(configured_slots):
            raise ValueError(
                "training_task_slot must be globally unique, got "
                f"{configured_slots}"
            )

        self.task_suites = tuple(suite for suite, _, _ in task_specs)
        self.task_ids = [task_id for _, task_id, _ in task_specs]
        # Compatibility for diagnostics that only ever construct one suite.
        self.suite = (
            self.task_suites[0]
            if len(set(self.task_suites)) == 1 else "multi_suite"
        )
        k = len(task_specs)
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

        # 有序扫描的跨 worker 分片。RLinf 传 `seed_offset = rank * stage_num +
        # stage_id`（全局唯一的 worker 序号）和 `total_num_processes =
        # world_size * stage_num`（worker 总数），正好是分片需要的两个量 ——
        # 不必自己去问 rank 或 stage。
        # worker w 从 w * per_task 起步，每次跳 n_workers * per_task，于是
        # 各 worker 的轨迹互不相交，并集恰好是名义集数。
        n_workers = max(1, int(total_num_processes))
        sweep_offset = int(seed_offset) * per_task
        sweep_stride = n_workers * per_task
        self.subs = [
            _TaskWorlds(cfg, suite, tid, per_task, self._seed + 1000 * i,
                        sweep_offset=sweep_offset, sweep_stride=sweep_stride)
            for i, (suite, tid, _) in enumerate(task_specs)
        ]
        # world index -> (sub-env, local index); contiguous blocks per task
        self.slices = [
            slice(i * per_task, (i + 1) * per_task) for i in range(k)
        ]
        self.training_task_slots = tuple(configured_slots)
        self._training_task_slot_per_env = torch.tensor(
            [slot for slot in self.training_task_slots for _ in range(per_task)],
            dtype=torch.long,
        )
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
        self.reward_mode = str(cfg.get("reward_mode", "sparse"))
        if self.reward_mode not in ("sparse", "predicate_progress"):
            raise ValueError(
                "reward_mode must be 'sparse' or 'predicate_progress', got "
                f"{self.reward_mode!r}"
            )

        # ⚠ `freeze_worlds_on_success`: without it, a world that satisfies the
        # goal predicate keeps executing whatever the policy predicts for the
        # rest of the episode (`max_episode_steps`, e.g. 528). Watched
        # recordings: on tasks where `success_once=True` but the end-of-episode
        # predicate reads False, the arm visibly keeps moving after the goal is
        # met and knocks the placed object(s) back out -- not a physics or
        # policy bug, just nothing telling it to stop. Default OFF: this
        # changes the executed trajectory for every downstream consumer
        # (training rollouts, eval videos, `success_at_end`-style metrics),
        # so it must be an explicit opt-in, not a silent behavior change.
        # A world becomes frozen once `_success_once` is true for it -- reused
        # rather than re-derived, so a world that gets reset to a fresh
        # episode (`_success_once` cleared) unfreezes automatically.
        #
        # ⚠️ A zero action alone is NOT enough. First cut zeroed the action
        # (a true hold in `WarpTorqueOSC`'s incremental gripper convention)
        # but left the batched physics step running for the frozen world just
        # like every other world -- MJWarp has no "skip this world" primitive,
        # `mjw.step` always advances the whole batch. Measured on t5 (book
        # into the caddy's back compartment): zero-action alone fixed 3 of 4
        # previously-flipping tasks, but t5 still flipped, because CPU-strict's
        # own episode stops literally the instant the predicate first reads
        # true -- it never gives physics the further ~300 steps that our
        # zero-action world was still passively integrating (gravity, contact
        # settling) after that instant. `snapshot_worlds`/`restore_worlds`
        # (already used to let a partial `reset()` sit out the shared-batch
        # settle without perturbing its siblings -- see
        # `test_partial_reset_only_touches_the_named_worlds`) is reused here
        # for the same isolation guarantee: capture a world's full state the
        # step it first succeeds, then roll it back to that exact snapshot
        # after every subsequent batched step, so from the outside its
        # qpos/qvel never move again -- matching what CPU-strict's early stop
        # actually captures, not an approximation of it.
        self.freeze_worlds_on_success = bool(cfg.get("freeze_worlds_on_success", False))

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
        self._last_predicate_potential = torch.zeros(n, dtype=torch.float32)
        # global world index -> `snapshot_worlds` dict, for
        # `freeze_worlds_on_success`. Plain reassignment (not `.clear()`) so
        # this is also safe the first time `__init__` calls `_init_metrics`,
        # before the attribute has ever existed.
        self._frozen_snapshots: dict[int, dict] = {}

    def _reset_metrics(self, idx: Optional[torch.Tensor] = None) -> None:
        if idx is None:
            self._init_metrics()
            return
        self._success_once[idx] = False
        self._returns[idx] = 0.0
        self._success_episode_len[idx] = 0
        self._prev_step_reward[idx] = 0.0
        self._last_predicate_potential[idx] = 0.0
        # A world starting a fresh episode must not stay frozen from its
        # previous one.
        for i in torch.as_tensor(idx).reshape(-1).tolist():
            self._frozen_snapshots.pop(int(i), None)

    def _calc_step_reward(
        self, terminations: torch.Tensor, dense_reward: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        penalty = -1.0 if self.use_step_penalty else 0.0
        sparse = penalty + self.reward_coef * terminations.float()
        if self.use_rel_reward:
            diff = sparse - self._prev_step_reward
            self._prev_step_reward = sparse
            sparse = diff
        if dense_reward is None:
            return sparse
        return sparse + dense_reward.float()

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
            # ⚠ IDENTITY MUST TRAVEL WITH THE VALUE.
            #
            # `EnvWorker.env_evaluate_step` emits episode metrics through a
            # boolean mask -- `infos["episode"][key][newly_done]` -- which keeps
            # only the worlds that finished in this chunk and COMPACTS them.
            # World identity is destroyed there, and the per-chunk pieces are
            # then concatenated in COMPLETION order.
            #
            # Because a successful episode terminates early and a failing one
            # runs to the step limit, that concatenation puts every success
            # before every failure.  Any consumer that recovers per-task results
            # by slicing contiguous blocks therefore reads a sorted array and
            # reports a monotonically decreasing "per-task success rate" that has
            # nothing to do with the tasks.  Measured 2026-08-26 on libero_10:
            # the env's own per-world vector was
            #   [1,1,1,0,1,1,0,0,0,1,0,0,1,1,1,0,1,1,1,1]
            # while the driver received
            #   [1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0]
            # -- same count (13), sorted order.  Totals stayed correct, which is
            # why this survived so long.
            #
            # The mask is applied uniformly to every key in this dict, so
            # shipping the slot alongside the score makes attribution
            # recoverable without touching RLinf or relying on any ordering.
            "training_task_slot": self._training_task_slot_per_env.clone(),
            "world_index": torch.arange(
                self.num_envs, dtype=torch.long,
                device=self._success_once.device,
            ),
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
              randomize: Optional[bool] = None, advance: bool = True,
              state_ids=None):
        """`randomize=False` replays the init-state bank in order.

        Needed to compare two conditions: with random initial states the two runs
        differ in more than the variable under test, which is how the first
        version of the fan-out test produced a difference that had nothing to do
        with action routing.

        ⚠ `randomize=None` (the default) now RESOLVES FROM CONFIG rather than
        meaning `True`.  `use_fixed_reset_state_ids` and
        `use_ordered_reset_state_ids` were written into every generated env
        config by `compile_global_run.build_libero_env_config` and **read by
        nobody** -- this class never looked at them.  RLinf's `EnvWorker` calls
        `env.reset()` with no arguments, so every evaluation drew RANDOM initial
        states from the 50-state bank while its config, its launcher
        (`RLINF_EVAL_DO_SAMPLE`-style intent) and its result JSON all described a
        fixed ordered sweep.  The CPU comparator meanwhile consumes states
        0..n-1 in order, so the "paired on the same initial states" claim those
        two sides were compared under was never true.

        Resolving from config makes the declared protocol the executed one; an
        explicit argument still wins, which is what the diagnostics rely on.
        """
        randomize = resolve_reset_randomize(self.cfg, randomize)
        if indices is None:
            for sub in self.subs:
                sub.env.reset(randomize=randomize, advance=advance, state_ids=state_ids)
                # ⚠️ 在 settle() **之前**取参考，这一点是实测逼出来的。
                #
                # 先写的版本放在 settle() 之后，理由是「settle 后的 qpos 才是策略真正
                # 看到的起点」。`test_deterministic_reset_is_actually_deterministic`
                # 立刻变红：`reset(randomize=False)` 的变异从 ~0 涨到 6.2e-3。
                #
                # 根因：settle 后的 qpos 带着**世界间 1.6e-5 的差异**，那是 CUDA 并行
                # 归约次序造成的（同一实验在 warp CPU 后端上是 bit-identical，所以不是
                # 内在的）。放在 settle 之后，等于把这点浮点噪声**固化**成每个世界各自
                # 的控制目标，再由 nullspace_kp=10 持续放大。
                #
                # 放在 settle 之前，取到的是刚写入的标称初始姿态：确定、无归约噪声，
                # 而作为冗余自由度的姿态偏好，它不需要精确到 1e-5。
                sub.controller.reset()
                sub.settle()
                # 零空间参考必须跟上本 episode 的真实初始姿态。
                #
                # `WarpTorqueOSC.__init__` 快照的是**构造那一刻**的 qpos，而控制器在
                # `_TaskWorlds.__init__` 里、`WarpVecEnv` 还没 reset 时就构造了 ——
                # 那时 qpos 还是 `mjm.qpos0`。RL 主线又从不调用 `controller.reset()`
                # （调用它的全是 flow_* / diagnose_* / bench_*），这个快照于是永不更新。
                #
                # 实测：libero_10 的 t2/t3/t8/t9 参考与真实初始姿态差 2.42-2.47 rad
                # ≈ 139°-142°，而参考与 qpos0 逐位相等。nullspace_kp=10.0 的零空间力矩
                # 因此每一步都在把手臂拉向一个不属于本 episode 的姿态。
                #
                # 必须在 settle() **之后**：settle 让状态落定，此刻的 qpos 才是策略
                # 真正看到的起点。
                sub.controller.reset()
                sub.reset_predicate_progress()
            self._elapsed.zero_()
            self._reset_metrics()
        else:
            self._reset_indices(indices)
        return self._observe(), self._infos(self._success())

    def _reset_indices(self, indices: Sequence[int]) -> None:
        """Reset the given global world indices in place.

        Split out of `reset` so the non-finite guard reuses it rather than
        keeping a second copy of "which pieces of per-world state have to be
        rolled back". Three hand-copied lists of that kind is how the curb
        source ended up leaking in the other repo -- the copies drift, and the
        one that is missed fails silently.
        """
        idx = np.asarray(sorted(indices), dtype=np.int64)
        for sl, sub in zip(self.slices, self.subs):
            local = idx[(idx >= sl.start) & (idx < sl.stop)] - sl.start
            if len(local):
                sub.env.reset_worlds(local)
                # 同样在 settle 之前，理由见 `reset()` 里的长注释。
                # 只换这批世界的参考 —— 其它世界还在自己的 episode 中途，
                # 动它们等于在半路改变它们的控制目标。
                sub.controller.reset(indices=local)
                # 只沉降被重置的 world；其余 world 还在自己的 episode 中途。
                sub.settle(only=local)
                sub.reset_predicate_progress(indices=local)
        tidx = torch.as_tensor(idx, dtype=torch.long)
        self._elapsed[tidx] = 0
        self._reset_metrics(tidx)

    def _nonfinite_world_indices(self) -> list:
        """Global indices of worlds whose physics state is no longer finite.

        Reads `qpos`/`qvel` rather than the rendered observation: an image can
        still look plausible while the state behind it has already gone, and by
        the time the NaN reaches the image it has also reached the reward and
        the value target.
        """
        bad = []
        for sl, sub in zip(self.slices, self.subs):
            st = sub.env.observe(to_host=True)
            ok = (np.isfinite(st["qpos"]).all(axis=1)
                  & np.isfinite(st["qvel"]).all(axis=1))
            if not ok.all():
                bad.extend((sl.start + np.nonzero(~ok)[0]).tolist())
        return bad

    def _record_nonfinite(self, bad: Sequence[int], onsets: int = 0) -> None:
        """Count and announce a divergence event. Does NOT touch the worlds.

        Runs in both modes, so the event rate is measurable with handling on or
        off. `DETECT-ONLY` appears in the line when nothing was reset, because a
        log line that reads the same in both modes would make the two arms
        indistinguishable in the logs -- which is how the previous A/B lost its
        control arm.
        """
        self._nonfinite_hits += len(bad)
        self._nonfinite_worlds.update(int(i) for i in bad)
        if self._nonfinite_reported < 40:
            self._nonfinite_reported += 1
            action = ("resetting them; their episodes end here"
                      if self._nonfinite_guard
                      else "DETECT-ONLY: leaving them diverged, nothing reset")
            print(f"[mjwarp-env] NON-FINITE physics in worlds {sorted(bad)} -- "
                  f"{action}. "
                  f"(hit {self._nonfinite_hits}, onsets {self._nonfinite_onsets}, "
                  f"distinct worlds {len(self._nonfinite_worlds)}, control step "
                  f"{self._control_steps}) "
                  f"See mujoco_warp#1307 (no state check by design) and #1415 "
                  f"(newton-solver Cholesky lacks a pivot floor).", flush=True)

    def _check_obs_blind_spot(self, obs: dict, state_bad: set) -> None:
        """Report worlds whose observation is non-finite while physics is not.

        `state_bad` is what the qpos/qvel scan just found, so anything flagged
        here is by construction OUTSIDE that scan's reach -- which is the whole
        point of the check.
        """
        bad = None
        for key in ("main_images", "wrist_images", "states"):
            v = obs.get(key)
            if not torch.is_tensor(v) or not v.is_floating_point():
                continue
            flat = v.detach().reshape(v.shape[0], -1)
            good = torch.isfinite(flat).all(dim=1)
            bad = (~good) if bad is None else (bad | ~good)
        if bad is None or not bool(bad.any()):
            return
        only = [i for i in torch.nonzero(bad).flatten().tolist()
                if i not in state_bad]
        if not only:
            return              # already reported by the qpos/qvel scan
        self._nonfinite_obs_only += len(only)
        if self._nonfinite_obs_reported < 20:
            self._nonfinite_obs_reported += 1
            print(f"[mjwarp-env] OBS-BLIND-SPOT worlds {sorted(only)} have a "
                  f"non-finite OBSERVATION while qpos/qvel are finite -- the "
                  f"state scan cannot see this, and it feeds prev_values and "
                  f"prev_logprobs directly. (total {self._nonfinite_obs_only}, "
                  f"control step {self._control_steps})", flush=True)

    def _handle_nonfinite(self, bad: Sequence[int]) -> None:
        """Reset the diverged worlds. Only called when handling is enabled."""
        self._reset_indices(bad)

    def _snapshot_frozen_worlds(self, mask: torch.Tensor) -> None:
        """Capture full mutable state for worlds that just became frozen
        (transitioned to `_success_once=True` this step), keyed by GLOBAL
        world index. `_restore_frozen_worlds` rolls a world back to exactly
        this snapshot on every later step -- this is the reference point
        that rollback reproduces, so it has to be taken the same step the
        world succeeds, not later.
        """
        for gi in mask.nonzero(as_tuple=True)[0].tolist():
            for sl, sub in zip(self.slices, self.subs):
                if sl.start <= gi < sl.stop:
                    local = np.array([gi - sl.start], dtype=np.int64)
                    self._frozen_snapshots[gi] = sub.env.snapshot_worlds(local)
                    break

    def _restore_frozen_worlds(self, mask: torch.Tensor) -> None:
        """Roll already-frozen worlds back to their captured snapshot.

        `mjw.step` advances the *whole* batch every call -- there is no
        "skip this world" primitive -- so a frozen world still gets stepped
        by physics like every sibling; the only way to hold it still is to
        undo that step afterward. Reuses `snapshot_worlds`/`restore_worlds`,
        the same mechanism a partial `reset()` already uses to let some
        worlds sit out the shared-batch settle without perturbing the ones
        that were not named (`test_partial_reset_only_touches_the_named_worlds`
        pins that isolation guarantee at its own call site; grouping by task
        below and restoring one task's worlds per call keeps this call site
        inside the same guarantee rather than a new one).
        """
        by_task: dict[int, tuple[list[int], list[dict]]] = {}
        for gi in mask.nonzero(as_tuple=True)[0].tolist():
            snap = self._frozen_snapshots.get(gi)
            if snap is None:
                continue
            for task_i, sl in enumerate(self.slices):
                if sl.start <= gi < sl.stop:
                    locals_, snaps = by_task.setdefault(task_i, ([], []))
                    locals_.append(gi - sl.start)
                    snaps.append(snap)
                    break
        for task_i, (locals_, snaps) in by_task.items():
            combined = {key: np.concatenate([s[key] for s in snaps], axis=0)
                       for key in snaps[0]}
            self.subs[task_i].env.restore_worlds(
                combined, np.array(locals_, dtype=np.int64))

    def _step_task_blocks(
        self, actions: torch.Tensor
    ) -> tuple[set[int], set[int]]:
        """Advance every task block and classify mid-substep failures.

        The first set contains only worlds directly reported non-finite by the
        controller.  The second contains every world whose shared task block
        stopped before completing the nominal control interval.  Keeping the
        sets separate prevents conservative quarantine from inflating the
        measured physical-divergence rate.
        """
        substep_bad: set[int] = set()
        incomplete_blocks: set[int] = set()
        for sl, sub in zip(self.slices, self.subs):
            local_bad = sub.step(actions[sl].cpu().numpy())
            if not local_bad:
                continue
            physical = {sl.start + int(i) for i in local_bad}
            block = set(range(sl.start, sl.stop))
            substep_bad.update(physical)
            incomplete_blocks.update(block)
            self._osc_substep_aborts += 1
            self._osc_quarantined_worlds += len(block)
            if self._osc_quarantine_reported < 20:
                self._osc_quarantine_reported += 1
                handling = (
                    "reset-and-truncate-block"
                    if self._nonfinite_guard
                    else (
                        "detect-only-no-reset"
                        if self._nonfinite_detect_only
                        else "uninstrumented-no-reset"
                    )
                )
                print(
                    "[mjwarp-env] OSC-SUBSTEP-ABORT "
                    f"task={sub.task_id} physical_bad={sorted(physical)} "
                    f"incomplete_block={sorted(block)} handling={handling}",
                    flush=True,
                )
        return substep_bad, incomplete_blocks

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
            step_actions = actions[:, t]
            # Snapshot BEFORE this step's physics, not after: this is "was
            # the world already frozen going into this step", which is what
            # both the action-zeroing below and the rollback after
            # `_step_task_blocks` need. `.clone()` because `_record_metrics`
            # further down OR's this step's terminations into
            # `_success_once` in place -- an alias would silently pick up
            # that update and make "newly frozen this step" read as empty.
            already_frozen = (
                self._success_once.clone() if self.freeze_worlds_on_success else None
            )
            if already_frozen is not None and already_frozen.any():
                # A zero action is a true hold, not an approximation of one:
                # `WarpTorqueOSC` adds `gripper_action_step * sign(action)` to
                # the gripper command each substep, and `sign(0) == 0`, so a
                # zero gripper channel is a zero increment -- whatever the
                # gripper was doing stays exactly where it was, same as the 6
                # zero pose deltas. Belt-and-suspenders alongside the
                # snapshot rollback below, not a substitute for it (t5:
                # zero-action alone was not enough, see the flag's own
                # docstring above).
                step_actions = step_actions.clone()
                step_actions[already_frozen.to(step_actions.device)] = 0.0
            substep_bad, incomplete_blocks = self._step_task_blocks(step_actions)
            if already_frozen is not None and already_frozen.any():
                # `mjw.step` just advanced the whole batch, frozen worlds
                # included -- undo that for them before anything downstream
                # (predicate check, observation, reward) reads their state.
                self._restore_frozen_worlds(already_frozen)
            self._elapsed += 1
            self._control_steps += 1
            if (self._nonfinite_summary_every
                    and self._control_steps % self._nonfinite_summary_every == 0):
                self._emit_nonfinite_summary(f"step {self._control_steps}")
            # Before anything reads the state. Checking after `_observe()` would
            # be too late: the NaN is already in the images handed to the policy.
            #
            # Detection runs if EITHER switch is on; handling only if the guard
            # proper is on. That split is the whole point -- see `__init__`.
            _detect = self._nonfinite_guard or self._nonfinite_detect_only
            scanned_bad = set(self._nonfinite_world_indices()) if _detect else set()
            # A typed mid-substep failure is already a direct physical
            # observation, including the case where qpos/qvel still look finite
            # but another persistent dynamics field has become non-finite.
            # It must not disappear merely because the outer state scan has a
            # narrower field of view.
            physical_bad = set()
            if _detect:
                physical_bad.update(substep_bad)
                physical_bad.update(scanned_bad)
            diverged = sorted(physical_bad)
            _cur = set(physical_bad)
            _onsets = _cur - self._prev_nonfinite
            self._prev_nonfinite = _cur
            if diverged:
                self._nonfinite_onsets += len(_onsets)
                self._record_nonfinite(diverged, len(_onsets))
                if self._nonfinite_guard:
                    # A normal post-step scan resets only the worlds that are
                    # physically bad: their peers completed the full interval.
                    # A mid-substep exception is different: the whole shared
                    # task block stopped early, so every peer is quarantined.
                    # Otherwise a short, unrecorded control interval would be
                    # inserted into a supposedly fixed-rate trajectory.
                    quarantine = sorted(physical_bad | incomplete_blocks)
                    self._handle_nonfinite(quarantine)
                else:
                    quarantine = []
            else:
                quarantine = []
            success, dense_reward, potential = self._task_signal()
            self._last_predicate_potential = potential
            step_reward = self._calc_step_reward(success, dense_reward)
            # RAW success, before any ignore_terminations suppression
            self._record_metrics(step_reward, success)
            if already_frozen is not None:
                newly_frozen = self._success_once & ~already_frozen
                if newly_frozen.any():
                    self._snapshot_frozen_worlds(newly_frozen)
            rewards[:, t] = step_reward
            terms[:, t] = success if not self.ignore_terminations else False
            truncs[:, t] = self._elapsed >= self.max_episode_steps
            # AFTER the column assignment above, which writes the whole column
            # and silently erased this flag when it was set earlier in the loop.
            # A reset world was teleported to a fresh initial state, so the rest
            # of this episode belongs to a different trajectory; marking it
            # truncated stops the two being spliced together.
            # ONLY when we actually reset. In detect-only mode the episode was
            # not interrupted, so marking it truncated would fabricate an
            # episode boundary that never happened and change the very rollout
            # the control arm exists to leave untouched.
            if quarantine:
                truncs[quarantine, t] = True
            _obs = self._observe()
            if _detect:
                self._check_obs_blind_spot(_obs, _cur)
            obs_list.append(_obs)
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

    def _emit_nonfinite_summary(self, reason: str) -> None:
        """Print the counts AND the rate. Callable from anywhere, by design."""
        # 条件是「探测有没有开」，不是「有没有发生过发散」。
        #
        # 原来写的是 `hits or detect_only`，于是 guard 开着、但这一跑干净时，
        # 汇总一次都不出声 —— 「仪器安静」和「仪器坏了」再次不可区分。这是同一
        # 形状的第三次：探针装在从不执行的文件里、汇总装在上游从不调用的钩子里、
        # 现在是汇总被「必须先出事」挡住。
        #
        # `hits=0` 本身就是测量结果，而且是周期路径仍然活着的唯一证据 ——
        # 恰恰是一次干净的跑最需要报出来的东西。
        if not (self._nonfinite_guard or self._nonfinite_detect_only):
            return
        mode = "DETECT-ONLY (nothing reset)" if not self._nonfinite_guard else "handling"
        world_control_steps = self._control_steps * self.num_envs
        per_k = (1000.0 * self._nonfinite_hits / world_control_steps
                 if world_control_steps else float("nan"))
        onset_k = (1000.0 * self._nonfinite_onsets / world_control_steps
                   if world_control_steps else float("nan"))
        # The rate, not just the count: the count is not comparable across runs
        # of different length, and comparing counts is what made the previous
        # arms look different when they were not.
        print(f"[mjwarp-env] NONFINITE-SUMMARY ({reason}) mode={mode} "
              f"hits={self._nonfinite_hits} "
              f"distinct_worlds={len(self._nonfinite_worlds)} "
              f"{sorted(self._nonfinite_worlds)} "
              f"control_steps={self._control_steps} "
              f"world_control_steps={world_control_steps} "
              f"hits_per_1k_world_steps={per_k:.4f} "
              f"ONSETS={self._nonfinite_onsets} "
              f"onsets_per_1k_world_steps={onset_k:.4f} "
              f"obs_only_blind_spot={self._nonfinite_obs_only}  "
              f"osc_substep_aborts={self._osc_substep_aborts} "
              f"osc_quarantined_worlds={self._osc_quarantined_worlds}  "
              f"<-- compare ONSETS across arms, not hits", flush=True)

    def close(self) -> None:
        self._emit_nonfinite_summary("close")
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
            # Sampler/normalizer metadata only. The policy adapter transports it
            # unchanged but never passes it to TurboVLA's encoders.
            "training_task_slot": self._training_task_slot_per_env.clone(),
        }

    def _success(self) -> torch.Tensor:
        return torch.cat([sub.success() for sub in self.subs], dim=0)

    def _task_signal(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.reward_mode == "sparse":
            success = self._success()
            zeros = torch.zeros(self.num_envs, dtype=torch.float32)
            return success, zeros, zeros.clone()
        parts = [sub.success_and_progress() for sub in self.subs]
        return tuple(
            torch.cat([part[index] for part in parts], dim=0)
            for index in range(3)
        )

    def _infos(self, success: torch.Tensor) -> dict:
        return {
            "success": success.clone(),
            "episode": self._episode_info(success),
            "elapsed_steps": self._elapsed.clone(),
            "task_ids": torch.tensor(
                [t for sl, t in zip(self.slices, self.task_ids)
                 for _ in range(sl.stop - sl.start)], dtype=torch.long
            ),
            "training_task_slot": self._training_task_slot_per_env.clone(),
            "predicate_progress": self._last_predicate_potential.clone(),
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
