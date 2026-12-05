#!/usr/bin/env python3
"""
WarpVecEnv — a batched, GPU-parallel LIBERO simulation built directly on
mujoco_warp (MJWarp). This is NOT a MjSim facade: N worlds live in a single
mjw.Data and advance together in one `mjw.step`, so throughput scales with the
number of parallel environments — the setup used for large-scale GPU RL
(à la Isaac Gym / MJX).

Design
------
* One `mujoco.MjModel` (compiled from a LIBERO BDDL) is shared by all worlds;
  `mjw.put_model` uploads it once, `mjw.make_data(nworld=N)` allocates the batch.
* Actions are written straight into `data.ctrl` (shape (N, nu)) and stay on the
  GPU. The action space is therefore RAW ACTUATOR CONTROL (arm joint torques +
  gripper), NOT robosuite's CPU OSC delta-pose. RL policies learn this directly;
  it is the standard state-based-RL interface. (No gravity compensation is added
  — that is part of what a torque policy learns.)
* Observations default to STATE (qpos, qvel, task-object poses) — fastest for RL.
  Batched IMAGE rendering is also available via mujoco_warp's built-in ray-traced
  batch renderer (`enable_render()` / `render()`): pure CUDA (Warp BVH), no
  OpenGL/EGL needed, renders ALL N worlds in one call — works headless.
* Batched arrays are exposed both as host numpy (always works) and as zero-copy
  torch CUDA tensors via `wp.to_torch` (requires a torch build matching the GPU;
  on newer cards use an sm-compatible torch — verified on RTX 3090 / sm_86).

Reward / termination are pluggable (`reward_fn`); the default is a no-op
placeholder (zeros, never done) because task success requires wiring the LIBERO
BDDL goal predicate — that is a follow-up on top of this foundation.

Requires `PYTHONPATH` to include the mujoco_warp REPO ROOT (the dir that
*contains* the `mujoco_warp/` package), e.g. `~/sim/mujoco_warp`.
"""
from __future__ import annotations

import contextlib
import copy
import os
from typing import Callable, Optional

import numpy as np
import mujoco
import warp as wp
import mujoco_warp as mjw

# Guard against the classic footgun: pointing PYTHONPATH at the PARENT of the
# mujoco_warp repo resolves `mujoco_warp` to an empty namespace package (no
# put_model/make_data). PYTHONPATH must contain the repo ROOT (the dir that
# holds the `mujoco_warp/` package).
if not hasattr(mjw, "put_model"):
    raise ImportError(
        "`mujoco_warp` imported as an empty namespace package "
        f"(file={getattr(mjw, '__file__', None)}). Set PYTHONPATH to the mujoco_warp "
        "REPO ROOT, e.g. `export PYTHONPATH=~/sim/mujoco_warp:$PYTHONPATH` "
        "(the dir that CONTAINS the mujoco_warp/ package), not its parent."
    )


MJWARP_COMPATIBILITY_MODES = (
    "strict",
    "zero_box_mesh_margins",
    "disable_multiccd_nativeccd",
    "disable_nativeccd",
)


def apply_mjwarp_compatibility(mjm: "mujoco.MjModel", mode: str) -> dict:
    """Apply an explicit compatibility policy to a disposable runtime model."""
    if mode not in MJWARP_COMPATIBILITY_MODES:
        raise ValueError(
            f"unknown MJWarp compatibility mode {mode!r}; "
            f"expected one of {MJWARP_COMPATIBILITY_MODES}"
        )

    disable_before = int(mjm.opt.disableflags)
    changed_geoms: list[dict] = []
    changed_pairs: list[dict] = []
    if mode == "zero_box_mesh_margins":
        compatible_types = {
            int(mujoco.mjtGeom.mjGEOM_BOX),
            int(mujoco.mjtGeom.mjGEOM_MESH),
        }
        for geom_id in range(mjm.ngeom):
            old_margin = float(mjm.geom_margin[geom_id])
            if old_margin == 0.0 or int(mjm.geom_type[geom_id]) not in compatible_types:
                continue
            name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            mjm.geom_margin[geom_id] = 0.0
            changed_geoms.append(
                {
                    "id": geom_id,
                    "name": name or str(geom_id),
                    "geom_type": int(mjm.geom_type[geom_id]),
                    "old_margin": old_margin,
                    "new_margin": 0.0,
                }
            )
        for pair_id in range(mjm.npair):
            geom1 = int(mjm.pair_geom1[pair_id])
            geom2 = int(mjm.pair_geom2[pair_id])
            old_margin = float(mjm.pair_margin[pair_id])
            if (
                old_margin == 0.0
                or int(mjm.geom_type[geom1]) not in compatible_types
                or int(mjm.geom_type[geom2]) not in compatible_types
            ):
                continue
            mjm.pair_margin[pair_id] = 0.0
            changed_pairs.append(
                {
                    "id": pair_id,
                    "geom1_id": geom1,
                    "geom1_name": mujoco.mj_id2name(
                        mjm, mujoco.mjtObj.mjOBJ_GEOM, geom1
                    )
                    or str(geom1),
                    "geom2_id": geom2,
                    "geom2_name": mujoco.mj_id2name(
                        mjm, mujoco.mjtObj.mjOBJ_GEOM, geom2
                    )
                    or str(geom2),
                    "old_margin": old_margin,
                    "new_margin": 0.0,
                }
            )
    elif mode == "disable_multiccd_nativeccd":
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    elif mode == "disable_nativeccd":
        # Box-box only.  `collision_driver._narrowphase` rewrites
        # `(BOX, BOX) -> CollisionType.PRIMITIVE` when NATIVECCD is disabled,
        # replacing the GJK/EPA convex path with the analytic box collider.
        # That is the workaround upstream suggests for mujoco_warp#1526, where
        # box-box contacts are silently dropped because `_polytope4`'s
        # `MIN_DIST4 = 1e-17` is calibrated for fp64 and unreachable in fp32.
        #
        # ⚠ MEASURED, AND IT IS NOT A FIX FOR THIS PIPELINE.  On libero_10
        # task 6 (CPU MuJoCo 10/10, MJWarp 0/20), replaying one demo against
        # CPU for 120 control steps:
        #
        #   mode                        qvel err   object landing err
        #   strict                        9.07        0.0131
        #   zero_box_mesh_margins         6.88        0.0151
        #   disable_nativeccd            25.26        0.0347   <- worse
        #   disable_multiccd_nativeccd   14.39        0.0404   <- worse
        #
        # Contact-count disagreement does fall (2567 -> 2016 of 3000 substeps),
        # but both the velocity divergence and the task-relevant object landing
        # error get worse.  Kept as a named, recorded arm so the next person
        # does not re-run this experiment, NOT as a recommended setting.
        #
        # It does at least isolate the flag properly: unlike
        # `disable_multiccd_nativeccd` it leaves MULTICCD alone, so box-mesh and
        # mesh-mesh pairs keep multi-contact instead of degrading to one point.
        mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)

    disable_after = int(mjm.opt.disableflags)
    return {
        "mode": mode,
        "runtime_model_mutated": bool(
            changed_geoms or changed_pairs or disable_after != disable_before
        ),
        "source_assets_modified": False,
        "disableflags_before": disable_before,
        "disableflags_after": disable_after,
        "multiccd_disabled": bool(
            disable_after & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        ),
        "nativeccd_disabled": bool(
            disable_after & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        ),
        "changed_geoms": changed_geoms,
        "changed_pairs": changed_pairs,
    }

# ---------------------------------------------------------------------------
# Model construction from a LIBERO task (done once, on CPU/host).
# ---------------------------------------------------------------------------

def compiled_model_copy(sim_model) -> "mujoco.MjModel":
    """The only sanctioned way to take a task model out of a robosuite env.

    Takes `env.sim.model` (robosuite's wrapper) or a bare `mujoco.MjModel` and
    returns an independent copy of the COMPILED model.

    ⚠ Never route a model destined for simulation through
    `get_xml()` + `from_xml_string()`.  That round trip goes through
    `mj_saveLastXML`, which DROPS the compiler's `inertiagrouprange`; recompiling
    without it derives body inertia from EVERY geom group -- visual meshes
    included -- instead of only the collision group.  Measured 2026-08-26
    against the model `OffScreenRenderEnv` hands the CPU evaluation:

        libero_10/6 (LIVING_ROOM)   53.63 kg -> 96.84 kg   (1.81x)
        libero_10/2 (KITCHEN)      358.21 kg -> 426.93 kg  (1.19x)

    Every other model field was already identical, so nothing failed and nothing
    logged -- the MJWarp arm was simply a different physical problem from the CPU
    arm.  Fixing it recovered +10.2 pp on libero_10.

    Rendering-only consumers and the asset tooling that deliberately compiles
    MODIFIED XML are unaffected and keep their own paths; this exists so that
    anything feeding a physics engine has one obvious correct call.
    """
    model = getattr(sim_model, "_model", sim_model)
    return copy.deepcopy(model)


def libero_model_and_inits(suite: str, task_id: int, model_seed: Optional[int] = 0):
    """Return (mujoco.MjModel, init_states ndarray, task) for a LIBERO task.

    A throwaway LIBERO env compiles the scene; we keep only the host MjModel and
    the bank of flattened initial states. Needs a GL backend for the throwaway
    env (set MUJOCO_GL=egl/osmesa), but no rendering happens afterwards.
    """
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    # Model compilation does not need camera observations. Avoid constructing an
    # EGL / OSMesa context here; MJWarp owns rollout rendering after upload.
    env = ControlEnv(
        bddl_file_name=bddl,
        use_camera_obs=False,
        has_offscreen_renderer=False,
        camera_heights=64,
        camera_widths=64,
    )
    if model_seed is not None:
        env.seed(int(model_seed))
    env.reset()
    # Copy the model out of the throwaway env, then dispose of it.
    #
    # ⚠ `mjm` MUST NOT come from `get_xml()` + `from_xml_string()`.  That round
    # trip goes through `mj_saveLastXML`, which DROPS the compiler's
    # `inertiagrouprange`.  Recompiling without it makes MuJoCo derive body
    # inertia from EVERY geom group -- visual meshes included -- instead of only
    # the collision group, and the masses come out inflated:
    #
    #   libero_10/6 (LIVING_ROOM)   53.63 kg -> 96.84 kg   (1.81x)
    #   libero_10/2 (KITCHEN)      358.21 kg -> 426.93 kg  (1.19x)
    #
    # measured 2026-08-26 against the model `OffScreenRenderEnv` hands the CPU
    # evaluation, which is the semantic oracle.  Every other field compared
    # (solver, iterations, timestep, integrator, cone, impratio, disableflags,
    # geom counts, friction, solref, solimp, dof damping, actuator gains) was
    # already identical -- mass was the only divergence, and it silently made
    # the MJWarp arm a different physical problem from the CPU arm.
    # `deepcopy` reproduces the reference masses exactly (1.000x).
    #
    # The same defect is documented upstream in strands-labs/robots#181, where
    # it cost ~20pp of success after a backend switch and hit living-room props
    # hardest -- the same suites that fail here.
    #
    # `xml` is still returned: callers use it for collision simplification and
    # for run manifests.  It just must not be the source of the model.
    xml = env.sim.model.get_xml()
    mjm = compiled_model_copy(env.sim.model)
    init_states = np.asarray(bench.get_task_init_states(task_id), dtype=np.float32)
    env.close()
    return mjm, init_states, task, xml


# ---------------------------------------------------------------------------
# The batched environment.
# ---------------------------------------------------------------------------

def libero_control_substeps(model, control_freq: float = 20.0) -> int:
    """Physics steps per control interval: `(1/control_freq) / timestep`.

    20 Hz over MuJoCo's 0.002 s gives 25. Use this rather than a literal, so a
    model with a different timestep cannot silently halve the arm's authority.
    """
    n = max(1, round((1.0 / float(control_freq)) / float(model.opt.timestep)))
    return int(n)


class WarpVecEnv:
    """Batched GPU LIBERO env. Gym-vector-style reset()/step()."""

    def __init__(
        self,
        mjm: "mujoco.MjModel",
        num_worlds: int,
        *,
        init_states: Optional[np.ndarray] = None,
        substeps: int,          # keyword-only, no default: see below
        nconmax_per_world: int = 1024,
        njmax_per_world: int = 1600,
        reward_fn: Optional[Callable[["WarpVecEnv"], tuple]] = None,
        solver_iterations: Optional[int] = None,
        ls_iterations: Optional[int] = None,
        disable_contacts: bool = False,
        use_cuda_graph: bool = True,
        seed: Optional[int] = None,
        mjwarp_compatibility: str = "strict",
        sweep_offset: int = 0,
        sweep_stride: int = 0,
    ):
        assert num_worlds >= 1
        self.mjm = mjm
        self.N = int(num_worlds)
        self.nq, self.nv, self.nu = mjm.nq, mjm.nv, mjm.nu
        # ⚠️ `substeps` deliberately has NO default.
        #
        # It used to default to 1, i.e. one 2 ms physics step per control step.
        # LIBERO runs 20 Hz control over a 0.002 s timestep, so a control
        # interval is 25 steps -- the default was wrong for every closed-loop
        # use and right only for "set state and render". Getting it by omission
        # cost a full day: a full-scale command held for 48 control steps moved
        # the end effector 14 mm instead of 440 mm, every rollout scored 0/16,
        # and nothing raised. Shapes, keys and action routing all tested green.
        #
        # A default that is wrong for the main use is a trap, not a convenience.
        # Callers must now say what they mean; `libero_control_substeps(model)`
        # computes the right value for closed-loop LIBERO.
        self.substeps = max(1, int(substeps))
        self._reward_fn = reward_fn
        self._rng = np.random.default_rng(seed)
        # 按序扫描初始状态库的游标；见 `reset` 的说明。
        self._reset_cursor = 0
        # 跨 worker 的分片。每个 rank 各建一个 WarpVecEnv，游标各自从 0 起，
        # 于是所有 rank 走同一批状态 —— 单进程内的游标修好之后，这一层仍然
        # 让 2026-08-27 四套评测的「每任务 20 集」实为 10 个状态各跑两遍。
        # offset 把每个 worker 推到自己的起点，stride 让它跳过别人的份额。
        # stride 取 0 表示单 worker，退化成原来的逐 N 前进。
        self._sweep_offset = int(sweep_offset)
        self._sweep_stride = int(sweep_stride) or self.N

        # Physics-cost knobs. On LIBERO the per-step cost is dominated by mesh
        # collision (measured: it is ~all of the N-scaling; with contacts off the
        # batched step is flat in N). These let a throughput-oriented RL run trade
        # fidelity for speed. Applied to mjm.opt before upload (mutates mjm.opt).
        if solver_iterations is not None:
            mjm.opt.iterations = int(solver_iterations)
        if ls_iterations is not None:
            mjm.opt.ls_iterations = int(ls_iterations)
        if disable_contacts:
            mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

        # Bank of LIBERO init states (time, qpos, qvel) to sample resets from.
        self._init_states = init_states
        if init_states is not None:
            self._init_qpos_bank = init_states[:, 1 : 1 + self.nq].astype(np.float32)
            self._init_qvel_bank = init_states[:, 1 + self.nq : 1 + self.nq + self.nv].astype(np.float32)
        else:
            self._init_qpos_bank = None
            self._init_qvel_bank = None

        # Apply only an explicitly requested policy to this disposable runtime
        # model. Source XML and mesh assets are never written here.
        self.mjwarp_compatibility = apply_mjwarp_compatibility(
            mjm, mjwarp_compatibility
        )

        # MJWarp 3.13 raises inside the convex-narrowphase occupancy query the
        # first time a process needs a given CCD kernel variant. The guard is
        # installed here, at the lowest seam every warp env passes through,
        # rather than only in MJWarpLiberoEnv: a probe or benchmark that builds
        # a WarpVecEnv directly would otherwise have no protection. Code that
        # drives `mujoco_warp` without a warp env has to call install() itself.
        try:
            import mjwarp_ccd_kernel_cache_guard

            mjwarp_ccd_kernel_cache_guard.install()
        except (ImportError, RuntimeError):
            # Absent module, or an upstream that no longer matches the qualified
            # source -- in which case the defect may be gone and the guard must
            # not wrap something it has not qualified.
            pass

        # Upload model + allocate batched data on the GPU.
        # NOTE: make_data's nconmax/njmax are already PER-WORLD (see its docstring;
        # naconmax is the all-worlds total). We previously multiplied by N here,
        # which over-allocated the contact pool by N× (total = budget·N²) — that
        # bug inflated both memory and per-step cost superlinearly.
        self._m = mjw.put_model(mjm)
        self._d = mjw.make_data(
            mjm,
            nworld=self.N,
            nconmax=nconmax_per_world,
            njmax=njmax_per_world,
        )

        # Persistent staging buffer for ctrl writes (avoids per-step reallocation).
        self._ctrl_stage = wp.zeros((self.N, self.nu), dtype=float)
        self._steps = np.zeros(self.N, dtype=np.int64)

        # Batched ray-traced rendering (lazy; see enable_render/render).
        self._rc = None
        self._rgb_out = None
        self._render_cam_id = None

        # CUDA graph for the substep loop (the official mjwarp viewer does the
        # same): records `substeps × mjw.step` once, then replays with a single
        # launch — removes per-kernel launch overhead, which dominates at small N.
        # Captured lazily on the 2nd step() call (1st call eagerly JIT-compiles).
        self._use_graph = bool(use_cuda_graph) and wp.get_device().is_cuda
        self._graph = None
        self._stepped_once = False
        self._split_step1_graph = None
        self._split_step2_graph = None
        self._split_stepped_once = False
        self._split_stream = None
        self._split_torch_stream = None
        self._split_graph_capture_error = None
        if self._use_graph:
            try:
                import torch

                torch_device = wp.device_to_torch(self._d.qpos.device)
                self._split_torch_stream = torch.cuda.Stream(device=torch_device)
                self._split_stream = wp.stream_from_torch(
                    self._split_torch_stream
                )
            except (ImportError, RuntimeError) as exc:
                self._split_stream = None
                self._split_torch_stream = None
                self._split_graph_capture_error = f"stream setup failed: {exc!r}"

    # ---- lifecycle -------------------------------------------------------

    @classmethod
    def from_libero(cls, suite: str, task_id: int, num_worlds: int,
                    *, simplify_collision: bool = False, libero_reward: bool = False, **kw):
        """Build from a LIBERO task.

        simplify_collision=True merges each task object's convex-decomposition
        collision into a single bounding box — far fewer contacts, so you can use a
        tiny nconmax/njmax and reach much higher world counts / throughput (a
        training-speed variant; keep an unsimplified env for final validation).

        libero_reward=True attaches a batched geometric reward/success for the
        task's BDDL goal (see warp_libero_reward)."""
        mjm, inits, _task, xml = libero_model_and_inits(suite, task_id)
        if simplify_collision:
            from warp_collision_simplify import merge_object_collision
            mjm, _stats = merge_object_collision(mjm, xml)
        if libero_reward and kw.get("reward_fn") is None:
            from warp_libero_reward import make_libero_reward_fn
            kw["reward_fn"] = make_libero_reward_fn(mjm, suite, task_id)
        return cls(mjm, num_worlds, init_states=inits, **kw)

    def close(self):
        # Drop GPU references; warp frees on GC.
        self._d = None
        self._m = None
        self._ctrl_stage = None
        self._rc = None
        self._rgb_out = None
        self._graph = None
        self._split_step1_graph = None
        self._split_step2_graph = None
        self._split_stream = None
        self._split_torch_stream = None
        self._split_graph_capture_error = None

    # ---- state I/O -------------------------------------------------------

    def _write_qpos(self, qpos_batch: np.ndarray):
        wp.copy(self._d.qpos, wp.array(np.ascontiguousarray(qpos_batch, dtype=np.float32), dtype=float))

    def _write_qvel(self, qvel_batch: np.ndarray):
        wp.copy(self._d.qvel, wp.array(np.ascontiguousarray(qvel_batch, dtype=np.float32), dtype=float))

    def set_state(self, qpos: np.ndarray, qvel: Optional[np.ndarray] = None):
        """Set full state. qpos/qvel may be (nq,)/(nv,) (broadcast) or (N,·)."""
        qpos = np.asarray(qpos, dtype=np.float32)
        if qpos.ndim == 1:
            qpos = np.tile(qpos, (self.N, 1))
        self._write_qpos(qpos)
        if qvel is None:
            qvel = np.zeros((self.N, self.nv), dtype=np.float32)
        else:
            qvel = np.asarray(qvel, dtype=np.float32)
            if qvel.ndim == 1:
                qvel = np.tile(qvel, (self.N, 1))
        self._write_qvel(qvel)
        mjw.forward(self._m, self._d)

    def reset(self, *, randomize: bool = True, advance: bool = True,
              state_ids=None) -> dict:
        """Reset all worlds. If an init-state bank exists, sample from it.

        `randomize=False` sweeps the bank IN ORDER and (by default) advances a
        cursor, so a multi-epoch evaluation covers distinct initial states
        instead of replaying the same ones.

        ⚠ The cursor is not cosmetic.  Without it the ordered sweep was
        `arange(N) % n_bank`, i.e. always states `0..N-1`.  In the production
        evaluation each sub owns only `total_envs / ranks / tasks` worlds -- two
        -- so "20 episodes per task" was two distinct initial conditions replayed
        ten times, while the denominator still said 20.  That inflates the score
        if the first states happen to be easy and destroys the independence the
        Wilson interval assumes.

        ⚠ The cursor alone is not enough either.  Every RLinf rank builds its
        own env with its own cursor at zero, so a fixed cursor made each rank
        sweep 0..9 -- all of them the same 0..9.  The four-suite evaluation of
        2026-08-27 reported 20 episodes per task that were 10 states run twice,
        and 400 per suite that were 100 states run four times.  `sweep_offset`
        and `sweep_stride` shard the bank across workers so the union is what
        the denominator claims.

        `advance` (new, default True -- every existing caller keeps the
        evaluation-sweep behaviour above unchanged) lets a caller replay the
        CURRENT cursor position instead of moving past it: pass
        `advance=False` to get the exact same ordered indices on the next call
        too.  This exists because "sweep the bank" and "replay the identical
        state" are different needs that used to share one code path with no
        way to ask for the second one.

        ⚠ Measured 2026-08-28, two independent fresh processes (stock NEWTON,
        NEWTON+v5 pivot-floor -- identical to the pre-existing GPU-reduction
        noise floor documented elsewhere in this module, ~1e-7, so neither
        NEWTON path is implicated): two back-to-back `reset(randomize=False)`
        calls on ONE `WarpVecEnv` are `[0, 1]` then `[2, 3]` -- different bank
        states, exactly as this cursor is designed to produce for a sweep.
        `test_deterministic_reset_is_actually_deterministic` and
        `test_actions_reach_the_right_task_block` (both in
        `test_mjwarp_libero_env.py`) called `reset(randomize=False)` repeatedly
        expecting the SAME state back -- the sweep cursor was never the right
        primitive for that, `advance=False` is.  Diffing the qpos each call
        writes (not just the final settled qpos) showed the divergence
        originates entirely at THIS step, before any physics runs: the "reset
        is nondeterministic" symptom was two different, correctly-resolved,
        deterministic states.

        `state_ids` (new) goes one step further than `advance=False`: it
        bypasses `_reset_cursor`/`_sweep_offset` entirely and indexes the bank
        at exactly the ids given (mod `n_bank`).  `advance=False` still reads
        WHATEVER state the cursor currently sits at, so it is only
        order-independent if nothing else has touched that env's cursor first.
        Measured 2026-08-28: a contract-test module that shares one env
        fixture across many tests (`test_mjwarp_libero_env.py`'s module-scoped
        `env`) can have an earlier, unrelated test's `reset(randomize=False)`
        move the cursor from `[0,1]` to `[2,3]` before a later test's
        `advance=False` calls ever run -- so *which* state gets replayed
        depends on test execution order, and states differ in how much
        GPU-reduction settle noise they produce (measured floor at `[0,1]`:
        ~1e-4-4e-6; at `[2,3]`: ~5.6e-4-7.7e-5 for the same task, enough to
        make a fixed-multiple-of-floor assertion pass or fail depending on
        which state a preceding test happened to leave the cursor on). A
        caller that needs a SPECIFIC, reproducible state regardless of what
        ran before it should pass `state_ids=[...]`, not rely on the ambient
        cursor position.
        """
        if self._init_qpos_bank is not None:
            n_bank = self._init_qpos_bank.shape[0]
            if state_ids is not None:
                idx = np.asarray(state_ids, dtype=np.int64) % n_bank
                if idx.shape != (self.N,):
                    raise ValueError(
                        f"state_ids must have shape ({self.N},), got {idx.shape}"
                    )
            elif randomize:
                idx = self._rng.integers(0, n_bank, size=self.N)
            else:
                base = self._sweep_offset + self._reset_cursor
                idx = (base + np.arange(self.N)) % n_bank
                # 游标不取模：取模会破坏跨 rank 的分片间隔。只在用的时候对
                # n_bank 取模，超出库容时可见地回绕而不是悄悄错位。
                if advance:
                    self._reset_cursor += self._sweep_stride
            qpos = self._init_qpos_bank[idx]
            qvel = self._init_qvel_bank[idx]
        else:
            qpos = np.tile(self.mjm.qpos0.astype(np.float32), (self.N, 1))
            qvel = np.zeros((self.N, self.nv), dtype=np.float32)
        self.set_state(qpos, qvel)
        # Full reset has to clear the carried-over fields too, not just qpos/qvel.
        #
        # `reset_worlds` already did this; this path did not, and the asymmetry
        # was silent: qpos/qvel come back clean, so the state LOOKS reset, while
        # a NaN left in qacc_warmstart/act/ctrl is pulled straight back in by the
        # next `forward`/settle. The guard's entire remedy is "reset the world",
        # so half its reset surface was not actually cleaning up.
        self._clear_persistent(np.arange(self.N, dtype=np.int64))
        mjw.forward(self._m, self._d)
        self._steps[:] = 0
        if self._reward_fn is not None and hasattr(self._reward_fn, "reset"):
            self._reward_fn.reset(self)
        return self.observe(to_host=False)

    def reset_worlds(self, indices):
        """Reset only the given world indices (RL episodes end at different
        times; mjwarp has no partial-reset API, so read-modify-write the rows)."""
        idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.size == 0:
            return
        qpos = self._d.qpos.numpy()
        qvel = self._d.qvel.numpy()
        if self._init_qpos_bank is not None:
            pick = self._rng.integers(0, self._init_qpos_bank.shape[0], size=idx.size)
            qpos[idx] = self._init_qpos_bank[pick]
            qvel[idx] = self._init_qvel_bank[pick]
        else:
            qpos[idx] = self.mjm.qpos0.astype(np.float32)
            qvel[idx] = 0.0
        self._write_qpos(qpos); self._write_qvel(qvel)
        self._clear_persistent(idx)
        mjw.forward(self._m, self._d)
        self._steps[idx] = 0
        if self._reward_fn is not None and hasattr(self._reward_fn, "reset"):
            self._reward_fn.reset(self, idx)


    # Integration state that is not reconstructed solely from qpos/qvel.
    # ``time`` is included even though current LIBERO models do not use a
    # time-dependent actuator: snapshot/restore is a public primitive and must
    # remain correct when a later benchmark does.
    #
    # Measured, not assumed: injecting a NaN into one world, stepping, then
    # calling `reset_worlds` left 33 Data fields non-finite for that world --
    # including `qpos` itself. `reset_worlds` did write finite qpos, but the
    # settle steps that follow start the Newton solver from a NaN
    # `qacc_warmstart` and re-apply a NaN `ctrl`, so the world is poisoned again
    # within a few steps. A partial reset that leaves these is not a reset.
    _PERSISTENT_ACROSS_STEP = (
        "time", "ctrl", "qacc_warmstart", "qacc", "act",
    )
    # ``mjw.forward`` reconstructs qacc and may update solver workspace.  These
    # fields are inputs to the *next* solve, so a rollback has to put their
    # saved values back after forward.  Restoring them before forward only looks
    # complete when callers inspect qpos/qvel.
    _RESTORE_AFTER_FORWARD = frozenset(("qacc_warmstart", "qacc"))

    def snapshot_worlds(self, idx: np.ndarray) -> dict:
        """把 `idx` 这些 world 的完整可变状态取回主机。

        存在的理由：MJWarp 是批处理的，`mjw.step` 推进**所有** world，没有「只推进
        其中几个」的接口。所以「只让被重置的 world 沉降」只能靠：全体沉降 → 把其余
        world 还原回沉降前。

        必须覆盖 qpos/qvel **以及** `_PERSISTENT_ACROSS_STEP` —— 后者不会被
        `mjw.forward` 从 qpos/qvel 重算，漏掉它们会得到「看起来还原了其实没有」的
        状态（`_clear_persistent` 那条缺陷就是这么来的）。
        """
        idx = np.asarray(idx, dtype=np.int64)
        snap = {"qpos": self._d.qpos.numpy()[idx].copy(),
                "qvel": self._d.qvel.numpy()[idx].copy()}
        for name in self._PERSISTENT_ACROSS_STEP:
            arr = getattr(self._d, name, None)
            if arr is None:
                continue
            host = arr.numpy()
            if host.ndim < 1 or host.shape[0] != self.N:
                continue
            snap[name] = host[idx].copy()
        return snap

    def restore_worlds(self, snap: dict, idx: np.ndarray) -> None:
        """把 `snapshot_worlds` 取回的状态写回 `idx` 这些 world。"""
        idx = np.asarray(idx, dtype=np.int64)
        qpos = self._d.qpos.numpy(); qpos[idx] = snap["qpos"]
        qvel = self._d.qvel.numpy(); qvel[idx] = snap["qvel"]
        self._write_qpos(qpos); self._write_qvel(qvel)

        def restore_rows(names) -> None:
            for name in names:
                if name not in snap:
                    continue
                val = snap[name]
                arr = getattr(self._d, name, None)
                if arr is None:
                    continue
                host = arr.numpy()
                host[idx] = val
                wp.copy(
                    arr,
                    wp.array(
                        np.ascontiguousarray(host, dtype=host.dtype),
                        dtype=arr.dtype,
                    ),
                )

        pre_forward = (
            name for name in snap
            if name not in {"qpos", "qvel"} | self._RESTORE_AFTER_FORWARD
        )
        restore_rows(pre_forward)
        # forward() touches the whole batch. Preserve carried solver inputs
        # for every untouched sibling, while restoring selected rows to snap.
        after_forward = {}
        for name in self._RESTORE_AFTER_FORWARD:
            if name not in snap:
                continue
            arr = getattr(self._d, name, None)
            if arr is None:
                continue
            host = arr.numpy().copy()
            host[idx] = snap[name]
            after_forward[name] = (arr, host)
        mjw.forward(self._m, self._d)
        for arr, host in after_forward.values():
            wp.copy(
                arr,
                wp.array(np.ascontiguousarray(host, dtype=host.dtype), dtype=arr.dtype),
            )

    def _clear_persistent(self, idx: np.ndarray) -> None:
        """Zero the carried-over rows for `idx`. Missing fields are skipped:
        `act` only exists on models with actuator activation states."""
        for name in self._PERSISTENT_ACROSS_STEP:
            arr = getattr(self._d, name, None)
            if arr is None:
                continue
            host = arr.numpy()
            if host.ndim < 1 or host.shape[0] != self.N:
                continue          # not world-major; not ours to touch
            host[idx] = 0.0
            wp.copy(arr, wp.array(np.ascontiguousarray(host, dtype=host.dtype),
                                  dtype=arr.dtype))

    # ---- stepping --------------------------------------------------------

    def _apply_ctrl(self, actions):
        """Write actions (N, nu) into data.ctrl, staying on GPU where possible."""
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None and torch.is_tensor(actions):
            if actions.ndim == 1 and actions.shape[0] == self.nu:
                actions = actions.unsqueeze(0).expand(self.N, -1)
            if tuple(actions.shape) != (self.N, self.nu):
                raise ValueError(
                    f"actions must have shape ({self.N}, {self.nu}), "
                    f"got {tuple(actions.shape)}"
                )
            if actions.dtype != torch.float32:
                actions = actions.to(dtype=torch.float32)
            wp.copy(
                self._d.ctrl,
                wp.from_torch(actions.contiguous(), dtype=wp.float32),
            )
            return
        arr = np.ascontiguousarray(actions, dtype=np.float32)
        if arr.shape != (self.N, self.nu):
            arr = np.broadcast_to(arr, (self.N, self.nu)).copy()
        wp.copy(self._d.ctrl, wp.array(arr, dtype=float))

    def step(self, actions, *, return_obs: bool = True):
        """Advance all worlds by `substeps` sim steps under `actions` (N, nu).

        Returns (obs, reward, done, info) with batched leading dim N. `obs` stays
        GPU-resident (warp arrays, zero-copy) — call `.numpy()` or `as_torch()`
        only when you actually need host/torch data. Forcing a host sync every
        step is what made the naive version stall (worse under GPU contention),
        so it is opt-in via `return_obs=False` / `observe(to_host=True)`.
        """
        self._apply_ctrl(actions)
        if self._graph is not None:
            wp.capture_launch(self._graph)
        elif self._use_graph and self._stepped_once:
            # all kernels are JIT-compiled now; record the substep loop as a graph
            # (capture records without executing, so state is not advanced here)
            try:
                with wp.ScopedCapture() as capture:
                    for _ in range(self.substeps):
                        mjw.step(self._m, self._d)
                self._graph = capture.graph
            except Exception:
                self._use_graph = False   # capture unsupported → stay eager
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                for _ in range(self.substeps):
                    mjw.step(self._m, self._d)
        else:
            for _ in range(self.substeps):
                mjw.step(self._m, self._d)
            self._stepped_once = True
        self._steps += self.substeps

        obs = self.observe(to_host=False) if return_obs else None
        if self._reward_fn is not None:
            reward, done = self._reward_fn(self)
        else:
            reward = np.zeros(self.N, dtype=np.float32)
            done = np.zeros(self.N, dtype=bool)
        info = {"steps": self._steps}
        return obs, reward, done, info

    def step_with_controller(self, actions, controller, *, return_obs: bool = True):
        """Advance one control interval with a GPU substep controller.

        ``controller.begin_action(actions)`` latches the policy command and
        ``controller.substep_targets()`` returns raw actuator controls before
        every MJWarp physics step. This supports closed-loop OSC/IK without a
        per-world CPU controller. The path is intentionally eager until its
        semantics pass the cross-engine gates; graph capture can be added later.
        """
        controller.begin_action(actions)
        for _ in range(self.substeps):
            self._apply_ctrl(controller.substep_targets())
            mjw.step(self._m, self._d)
        self._steps += self.substeps

        obs = self.observe(to_host=False) if return_obs else None
        if self._reward_fn is not None:
            reward, done = self._reward_fn(self)
        else:
            reward = np.zeros(self.N, dtype=np.float32)
            done = np.zeros(self.N, dtype=bool)
        return obs, reward, done, {"steps": self._steps}

    def step_with_split_controller(self, actions, controller, *, return_obs: bool = True):
        """Advance one control interval with a split-step GPU controller.

        Unlike the earlier experimental ``step_with_controller`` path, this uses
        MJWarp's public ``step1`` / ``step2`` API. ``step1`` refreshes kinematics,
        Jacobian inputs, inertia factorization, and bias forces at the current
        state; the controller then writes controls before ``step2`` advances the
        dynamics. This matches MuJoCo's control-callback timing and is required by
        operational-space torque control.
        """
        if self._use_graph and self._split_stream is None:
            # Torch OSC and MJWarp must share one non-default stream. Capturing
            # only the Warp side would race the controller's Torch kernels.
            self._use_graph = False
        try:
            import torch
        except ImportError:
            torch = None
        caller_stream = None
        if self._split_torch_stream is not None:
            caller_stream = torch.cuda.current_stream(
                self._split_torch_stream.device
            )
            self._split_torch_stream.wait_stream(caller_stream)
        torch_scope = (
            torch.cuda.stream(self._split_torch_stream)
            if self._split_torch_stream is not None
            else contextlib.nullcontext()
        )
        with torch_scope, wp.ScopedStream(
            self._split_stream, sync_enter=False, sync_exit=False
        ):
            if (
                self._use_graph
                and self._split_stepped_once
                and self._split_step1_graph is None
            ):
                try:
                    with wp.ScopedCapture(stream=self._split_stream) as capture:
                        mjw.step1(self._m, self._d)
                    self._split_step1_graph = capture.graph
                    with wp.ScopedCapture(stream=self._split_stream) as capture:
                        mjw.step2(self._m, self._d)
                    self._split_step2_graph = capture.graph
                except Exception as exc:
                    self._split_step1_graph = None
                    self._split_step2_graph = None
                    self._split_graph_capture_error = repr(exc)
                    self._use_graph = False

            began = False
            for _ in range(self.substeps):
                if self._split_step1_graph is None:
                    mjw.step1(self._m, self._d)
                else:
                    wp.capture_launch(
                        self._split_step1_graph, stream=self._split_stream
                    )
                if not began:
                    controller.begin_action(actions)
                    began = True
                self._apply_ctrl(controller.substep_controls())
                if self._split_step2_graph is None:
                    mjw.step2(self._m, self._d)
                else:
                    wp.capture_launch(
                        self._split_step2_graph, stream=self._split_stream
                    )
        if caller_stream is not None:
            caller_stream.wait_stream(self._split_torch_stream)
        self._split_stepped_once = True
        self._steps += self.substeps

        obs = self.observe(to_host=False) if return_obs else None
        if self._reward_fn is not None:
            reward, done = self._reward_fn(self)
        else:
            reward = np.zeros(self.N, dtype=np.float32)
            done = np.zeros(self.N, dtype=bool)
        return obs, reward, done, {"steps": self._steps}

    # ---- observations ----------------------------------------------------

    def observe(self, *, to_host: bool = False) -> dict:
        """State observation. Default: GPU-resident warp arrays (no sync).

        to_host=True copies to host numpy (a GPU->CPU sync; use sparingly).
        """
        if to_host:
            return {"qpos": self._d.qpos.numpy().copy(), "qvel": self._d.qvel.numpy().copy()}
        return {"qpos": self._d.qpos, "qvel": self._d.qvel}

    def observe_flat(self) -> np.ndarray:
        """Flat (N, nq+nv) host observation for a plain RL policy (syncs)."""
        return np.concatenate([self._d.qpos.numpy(), self._d.qvel.numpy()], axis=1)

    def as_torch(self) -> dict:
        """Zero-copy torch CUDA views of the live batched state (no host copy).

        Requires a torch build compatible with the GPU. Mutating these in place
        is possible for qpos/qvel/ctrl but call `mjw.forward` afterwards.
        """
        return {
            "qpos": wp.to_torch(self._d.qpos),
            "qvel": wp.to_torch(self._d.qvel),
            "ctrl": wp.to_torch(self._d.ctrl),
        }

    def body_xpos(self) -> np.ndarray:
        """(N, nbody, 3) world positions of all bodies (task-object poses)."""
        return self._d.xpos.numpy().copy()

    def site_xpos(self) -> np.ndarray:
        """(N, nsite, 3) world positions of all sites.

        LIBERO states goals against *region sites* (`basket_1_contain_region`,
        `flat_stove_1_cook_region`, ...), not bodies, and its own containment
        checks read the site frame — so a GPU-side reward that never leaves
        MJWarp needs these. mjwarp fills them in the same kinematics pass as
        `xpos`; `warp_libero_reward` asserts that numerically against CPU MuJoCo.
        """
        return self._d.site_xpos.numpy().copy()

    def site_xmat(self) -> np.ndarray:
        """(N, nsite, 3, 3) world rotations of all sites (mjwarp stores mat33f,
        unlike MuJoCo's flat 9-vector, so no reshape here)."""
        return self._d.site_xmat.numpy().copy()

    def contact_pairs(self) -> tuple:
        """(worldid[k], geom[k, 2]) over the ACTIVE contacts only.

        LIBERO's `on`/`in` predicates are `... and check_contact(A, B)`, and
        robosuite implements that by walking `sim.data.contact[:ncon]`. Reproducing
        the verdict on GPU therefore needs the contact list, not just poses.

        `nacon` is the active-contact count; `ncollision` is the broadphase pair
        count and is larger. Slicing by the wrong one silently mixes in stale
        entries left over from previous steps, which reads as intermittent phantom
        contact — so the count is read explicitly rather than assuming the arrays
        are exactly filled.
        """
        n = int(self._d.nacon.numpy().reshape(-1)[0])
        cap = int(self._d.contact.geom.shape[0])
        if n > cap:                      # overflow: report, never silently truncate
            raise RuntimeError(
                f"active contacts {n} exceed the allocated {cap}; raise "
                "nconmax_per_world (a truncated contact list understates contact)"
            )
        geom = self._d.contact.geom.numpy()[:n].copy()
        world = self._d.contact.worldid.numpy()[:n].copy()
        return world, geom

    # ---- batched image rendering (mujoco_warp ray tracer; no GL needed) ----

    def enable_render(self, width: int = 128, height: int = 128,
                      camera: str = "agentview", use_shadows: bool = False,
                      geom_groups=(1,), depth: bool = False, **rc_kwargs):
        """Set up mujoco_warp's batch renderer (ray tracing on Warp BVHs).

        Pure CUDA — no OpenGL/EGL, works on headless machines, and renders ALL
        N worlds in one `render()` call. Call once; then `render()` per frame.

        geom_groups: which geom groups to render. Default (1,) = VISUAL geoms
        only — robosuite/LIBERO puts collision geometry in group 0 (189 grey
        boxes/meshes here) and the textured visual geoms in group 1; mjw's own
        default [0,1,2] draws the collision shapes over everything (measured:
        grey blocky robot/cabinet). Pass (0,1,2) to see collision geometry.
        """
        cam_id = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id == -1:
            names = [mujoco.mj_id2name(self.mjm, mujoco.mjtObj.mjOBJ_CAMERA, i)
                     for i in range(self.mjm.ncam)]
            raise KeyError(f"camera '{camera}' not found; available: {names}")
        # Activate ONLY the requested camera: with cam_active=None mjw renders
        # every model camera (LIBERO has 7) each render() call — ~7x wasted rays.
        cam_active = [False] * self.mjm.ncam
        cam_active[cam_id] = True
        # rc_kwargs passes through mjw perf/visual flags, e.g. for faster obs
        # rendering: enable_specular=False, enable_emission=False,
        # enable_per_light_ambient=False (compile-time drops per the docs).
        self._rc = mjw.create_render_context(
            self.mjm, nworld=self.N,
            cam_res=(width, height),   # mjw convention is (width, height)
            render_rgb=True, render_depth=depth, use_shadows=use_shadows,
            enabled_geom_groups=list(geom_groups),
            cam_active=cam_active, **rc_kwargs,
        )
        self._depth_out = (wp.zeros((self.N, height, width), dtype=wp.float32,
                                    device=self._d.qpos.device) if depth else None)
        self._rgb_out = wp.zeros((self.N, height, width), dtype=wp.vec3,
                                 device=self._d.qpos.device)
        # get_rgb's camera_index is an index into the ACTIVE cameras (rgb_adr is
        # allocated per active cam), NOT the model camera id. One active cam -> 0.
        self._render_cam_id = 0

    def render(self, *, to_uint8: bool = True):
        """Ray-trace the current state of ALL N worlds → (N, H, W, 3) images.

        Returns float [0,1] array, or uint8 if to_uint8 (default). Requires
        enable_render() first. refit_bvh updates the acceleration structure for
        moved geometry each call.
        """
        if self._rc is None:
            raise RuntimeError("call enable_render() before render()")
        mjw.refit_bvh(self._m, self._d, self._rc)
        mjw.render(self._m, self._d, self._rc)
        mjw.get_rgb(self._rc, self._render_cam_id, self._rgb_out)
        img = self._rgb_out.numpy()          # (N, H, W, 3) float 0..1
        if to_uint8:
            img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
        return img

    def render_torch(self):
        """Ray-trace all worlds and return a zero-copy CUDA torch RGB view.

        The tensor has shape ``(N, H, W, 3)``, dtype float32, and values in
        ``[0, 1]``. It aliases the renderer output and is overwritten by the next
        render call, so callers that need to retain a frame must clone it.
        """
        if self._rc is None:
            raise RuntimeError("call enable_render() before render_torch()")
        import torch

        mjw.refit_bvh(self._m, self._d, self._rc)
        mjw.render(self._m, self._d, self._rc)
        mjw.get_rgb(self._rc, self._render_cam_id, self._rgb_out)
        image = wp.to_torch(self._rgb_out)
        if image.dtype != torch.float32:
            image = image.float()
        return image

    def render_depth(self, depth_scale: float = 1.0):
        """(N, H, W) float depth for the active camera. Needs enable_render(depth=True);
        call after render() (same refit/render pass fills both buffers)."""
        if self._depth_out is None:
            raise RuntimeError("enable_render(depth=True) first")
        mjw.get_depth(self._rc, self._render_cam_id, depth_scale, self._depth_out)
        return self._depth_out.numpy().copy()

    def set_model_field(self, name: str, values):
        """Per-world domain randomization: mjw Model fields have leading batch dim
        (default 1 = shared). Upload shape (K, ...) and worlds index it as
        field[worldid % K] (the documented modulo rule). Example:
        env.set_model_field('geom_friction', arr_of_shape_(N,ngeom,3))."""
        cur = getattr(self._m, name)
        arr = np.ascontiguousarray(values, dtype=np.float32)
        # vector fields (e.g. geom_friction) are wp arrays of vec3: numpy trailing
        # dim folds into the element dtype, so build first, then check batch shape.
        new = wp.array(arr, dtype=cur.dtype, device=self._d.qpos.device)
        assert new.shape[1:] == cur.shape[1:], \
            f"shape mismatch: field {name} is {tuple(cur.shape)}, got {tuple(new.shape)}"
        setattr(self._m, name, new)


if __name__ == "__main__":  # tiny smoke test
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()

    env = WarpVecEnv.from_libero(a.suite, a.task_id, a.worlds)
    env.reset()
    act = np.zeros((a.worlds, env.nu), dtype=np.float32)
    for _ in range(a.steps):
        env.step(act, return_obs=False)
    obs = env.observe(to_host=True)
    print(f"after {a.steps} steps: qpos {obs['qpos'].shape} qpos[0] sum={obs['qpos'][0].sum():.4f}")
    env.close()
    print("smoke OK")
