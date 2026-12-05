#!/usr/bin/env python3
"""The MJWarp backend must satisfy the contract `EnvWorker` actually uses.

Taken from `EnvWorker`, not from `LiberoEnv`'s 1062 lines: constructor keywords,
`reset() -> (obs, infos)`, `chunk_step() -> 5-tuple of per-step data`,
`update_reset_state_ids()`, a settable `is_start`.

Runs on a real GPU with a real LIBERO task on purpose. Mocking `WarpVecEnv`
would leave the two things most likely to be wrong untested -- the observation
keys RLinf's model adapters read, and whether success comes from the verified
GPU predicates rather than something re-derived here.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
pytest.importorskip("mujoco_warp")
pytest.importorskip("libero")
if not torch.cuda.is_available():
    pytest.skip("MJWarp needs a GPU", allow_module_level=True)

from mjwarp_libero_env import (  # noqa: E402
    MJWarpLiberoEnv,
    apply_newton_pivot_floor,
    register_with_rlinf,
)

NUM_ENVS, CHUNK, ACTION_DIM = 4, 3, 7
TASK_IDS = [0, 1]          # two tasks -> exercises the K-way partition


class _Cfg(dict):
    """OmegaConf-ish: RLinf passes a DictConfig, which supports both."""
    __getattr__ = dict.get


@pytest.fixture(scope="module")
def env():
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               # 8 steps is far below any expert demo: these are contract tests
               # and want speed, not solvable episodes. Stated, not inherited.
               check_episode_budget=False,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=NUM_ENVS, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=TASK_IDS)
    yield e
    e.close()


def test_reset_returns_rlinf_observation_keys(env):
    """These exact keys are what every RLinf model adapter reads; renaming one
    would fail deep inside a policy rather than here."""
    obs, infos = env.reset()
    assert set(obs) == {
        "main_images", "wrist_images", "states", "task_descriptions",
        "training_task_slot",
    }
    assert obs["main_images"].shape[0] == NUM_ENVS
    assert obs["wrist_images"].shape[0] == NUM_ENVS
    assert obs["states"].shape == (NUM_ENVS, 8), obs["states"].shape
    assert len(obs["task_descriptions"]) == NUM_ENVS
    assert isinstance(obs["task_descriptions"][0], str)
    assert obs["training_task_slot"].dtype == torch.long
    assert obs["training_task_slot"].tolist() == [0, 0, 1, 1]
    assert "success" in infos


def test_benchmark_newton_installs_the_pivot_floor_before_first_step(env):
    """A finite run is not proof if the repair was never wired into the env.

    The fixture constructs real LIBERO models under their source NEWTON solver;
    every task block must therefore record the active blocked-Cholesky repair.
    """
    assert all(
        sub.newton_pivot_floor["status"] == "ACTIVE" for sub in env.subs
    )
    assert all(sub.newton_pivot_floor["nv"] > 32 for sub in env.subs)


def test_pivot_floor_can_only_be_disabled_explicitly(env):
    """The upstream-reproduction arm remains available but is loud and typed."""
    import mujoco

    result = apply_newton_pivot_floor(
        env.subs[0].mjm,
        int(mujoco.mjtSolver.mjSOL_NEWTON),
        _Cfg(newton_pivot_floor=False),
    )
    assert result == {
        "status": "DISABLED_EXPLICITLY",
        "requested": False,
        "reason": "diagnostic upstream-reproduction arm",
    }


def test_chunk_step_returns_the_five_tuple_per_step(env):
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    obs_list, rewards, terms, truncs, infos_list = env.chunk_step(actions)
    assert len(obs_list) == CHUNK and len(infos_list) == CHUNK
    assert rewards.shape == (NUM_ENVS, CHUNK)
    assert terms.shape == (NUM_ENVS, CHUNK) and terms.dtype == torch.bool
    assert truncs.shape == (NUM_ENVS, CHUNK) and truncs.dtype == torch.bool
    assert set(obs_list[-1]) == {
        "main_images", "wrist_images", "states", "task_descriptions",
        "training_task_slot",
    }


def test_truncation_fires_at_max_episode_steps(env):
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    seen = False
    for _ in range(4):                     # 4 * 3 = 12 > max_episode_steps 8
        _, _, _, truncs, _ = env.chunk_step(actions)
        seen = seen or bool(truncs.any())
    assert seen, "elapsed-step truncation never fired"


def test_success_comes_from_the_verified_gpu_predicates(env):
    """Not re-derived here: the same `evaluate_goal_predicates` that agrees with
    LIBERO's `_check_success` on 12,163 states. Checked per task block, since
    each sub-env resolves its own goal."""
    env.reset()
    _, infos = env.reset()
    got = infos["success"].numpy()
    expect = np.concatenate([sub.success().numpy() for sub in env.subs])
    assert np.array_equal(got, expect)
    assert len(expect) == NUM_ENVS


def test_is_start_and_reset_state_ids_exist(env):
    """EnvWorker calls both unconditionally; a missing one dies mid-rollout."""
    env.is_start = True
    assert env.is_start is True
    env.is_start = False
    assert env.is_start is False
    assert env.update_reset_state_ids() is None


def test_partial_reset_only_touches_the_named_worlds(env):
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    env.chunk_step(actions)
    before = env._elapsed.clone()
    assert before.min() > 0
    env.reset(indices=[0, 2])          # one world from each task block
    assert env._elapsed[0] == 0 and env._elapsed[2] == 0
    assert env._elapsed[1] == before[1] and env._elapsed[3] == before[3]


def test_restore_worlds_restores_solver_state_after_forward(env):
    """A rollback is incomplete when ``forward`` overwrites its warm start.

    ``qacc_warmstart`` and ``qacc`` are inputs to the next Newton solve.  They
    must therefore be copied back *after* ``mjw.forward`` has reconstructed
    kinematics from qpos/qvel.  Checking only qpos/qvel would let this defect
    stay invisible until a long contact-rich rollout diverges.
    """
    sub = env.subs[0].env
    env.reset(randomize=False)
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    actions[:, :, 0] = 0.4
    env.chunk_step(actions)

    worlds = np.arange(sub.N, dtype=np.int64)
    snap = sub.snapshot_worlds(worlds)
    assert "qacc_warmstart" in snap and "qacc" in snap

    # Move far enough away that forward cannot coincidentally reconstruct the
    # saved solver state, then demand a complete round trip.
    sub._clear_persistent(worlds)
    sub.restore_worlds(snap, worlds)
    got_warmstart = sub._d.qacc_warmstart.numpy()
    got_qacc = sub._d.qacc.numpy()
    assert np.array_equal(got_warmstart, snap["qacc_warmstart"])
    assert np.array_equal(got_qacc, snap["qacc"])


def test_bad_action_shape_is_refused(env):
    with pytest.raises(ValueError, match="num_envs, chunk, action_dim"):
        env.chunk_step(torch.zeros(NUM_ENVS, ACTION_DIM))


def test_actuator_width_actions_are_refused(env):
    """RLinf's LIBERO branch emits 7-D OSC. The first version of this backend fed
    whatever it got straight to `WarpVecEnv.step`, which takes (N, nu) actuator
    commands -- the arm would have run on garbage while everything still 'worked'
    numerically. The first version of THIS test hid it by passing nu-wide zeros,
    i.e. it was written against the implementation, not the contract."""
    nu = env.subs[0].mjm.nu
    assert nu != ACTION_DIM, "this guard needs nu != 7 to mean anything"
    with pytest.raises(ValueError, match="7-D OSC"):
        env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, nu))


def test_osc_actions_actually_move_the_arm(env):
    """A zeros-only test would pass even if the controller were never applied."""
    env.reset()
    before = env.subs[0].env.observe(to_host=True)["qpos"].copy()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    actions[:, :, 0] = 1.0                       # push +x
    env.chunk_step(actions)
    after = env.subs[0].env.observe(to_host=True)["qpos"]
    assert np.abs(after - before).max() > 1e-4, "OSC action produced no motion"


def test_freeze_worlds_on_success_holds_already_succeeded_worlds_still():
    """Without this flag, a world that already satisfies the goal predicate
    keeps executing whatever the policy predicts for the rest of the episode
    -- recorded videos showed the arm visibly knock the placed object(s) back
    out afterward. `freeze_worlds_on_success=True` must make a non-zero action
    produce NO motion on an already-succeeded world while a sibling world with
    the same action still moves normally -- proving the freeze is per-world,
    not a global stop.
    """
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               check_episode_budget=False, freeze_worlds_on_success=True,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=2, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=[0])
    try:
        e.reset()
        # Let reset's own settle tail finish before measuring: an object can
        # still be shedding a few mm of gravity-settle noise on the very next
        # step regardless of any arm action, and that noise (seen on a single
        # non-arm qpos index, unrelated to the actuated joints) would leak
        # into "did the ARM move" if measured immediately post-reset.
        e.chunk_step(torch.zeros(2, CHUNK, ACTION_DIM))
        e._success_once[0] = True   # world 0: already succeeded; world 1: not
        before = e.subs[0].env.observe(to_host=True)["qpos"].copy()
        actions = torch.zeros(2, CHUNK, ACTION_DIM)
        actions[:, :, 0] = 1.0                       # push +x, both worlds
        e.chunk_step(actions)
        after = e.subs[0].env.observe(to_host=True)["qpos"]
        moved0 = np.abs(after[0] - before[0]).max()
        moved1 = np.abs(after[1] - before[1]).max()
        # An absolute near-zero threshold on `moved0` is unrealistic here: a
        # free object can carry a slowly-decaying gravity-settle residual on
        # a single non-arm qpos index for several steps after reset, entirely
        # independent of any commanded action (measured up to ~3e-3 even with
        # a settle chunk already burned before the "before" snapshot). What
        # `freeze_worlds_on_success` actually has to guarantee is that the
        # frozen world is NOT responding to the pushed action the way its
        # non-frozen sibling (same action, same task) demonstrably does --
        # the separation, not an absolute floor, per the same philosophy as
        # `test_actions_reach_the_right_task_block`.
        assert moved1 > 1e-4, (
            f"non-frozen sibling world did not move ({moved1:.3e}) -- "
            "test action too weak to be a meaningful reference")
        assert moved0 < moved1 / 10.0, (
            f"frozen world moved {moved0:.3e}, not far enough below its "
            f"non-frozen sibling's {moved1:.3e} -- freeze_worlds_on_success "
            "did not suppress the pushed action")
    finally:
        e.close()


def test_freeze_worlds_on_success_holds_bit_exact_across_multiple_chunks():
    """Not just "moved much less than its sibling" (the previous test's
    relative bound, which only exercises the zero-action layer) -- across
    SEVERAL more chunks after freezing, the frozen world's qpos must be
    bit-for-bit identical to the snapshot taken the moment it froze. This is
    the property CPU-strict's own early stop actually has (nothing runs
    after success, so nothing can move); zero-action alone does not
    reproduce it -- t5 (book into the caddy's back compartment) still
    drifted out of the success region over the following ~300 passive
    steps with zero-action-only. `_snapshot_frozen_worlds` is called
    directly here (matching what `chunk_step` does internally on the step a
    world's `_success_once` transitions) so this exercises the actual
    snapshot/restore round trip, not just the zero-action belt-and-suspenders
    layer the previous test covers.
    """
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               check_episode_budget=False, freeze_worlds_on_success=True,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=2, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=[0])
    try:
        e.reset()
        e.chunk_step(torch.zeros(2, CHUNK, ACTION_DIM))
        e._success_once[0] = True
        e._snapshot_frozen_worlds(e._success_once)
        frozen_at = e.subs[0].env.observe(to_host=True)["qpos"][0].copy()
        actions = torch.zeros(2, CHUNK, ACTION_DIM)
        actions[:, :, 0] = 1.0                       # push +x, several chunks
        for _ in range(4):
            e.chunk_step(actions)
        after = e.subs[0].env.observe(to_host=True)["qpos"][0]
        assert np.array_equal(after, frozen_at), (
            f"frozen world drifted from its snapshot over later chunks: "
            f"max diff {np.abs(after - frozen_at).max():.3e}")
    finally:
        e.close()


def test_freeze_worlds_on_success_does_not_perturb_sibling_worlds(tmp_path):
    """Compare freeze and no-freeze from the same full live-runtime state.

    Independent reset/settle trajectories already differ before freezing. This
    test captures all nested Data arrays and controller state after one shared
    prelude, checks a no-freeze repetition, then exercises the actual wrapper
    freeze callsite. World0 receives zero actions in every arm, so the changed
    operation is its rollback; world1 receives the same +x commands. The1e-5
    qpos tolerance admits GPU reduction noise under this causal comparison.
    """
    import json
    from warp_test_replay import LiveWarpReplay

    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               check_episode_budget=False, freeze_worlds_on_success=False,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=2, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=[0])
    try:
        e.reset(randomize=False, state_ids=[0, 1])
        e.chunk_step(torch.zeros(2, CHUNK, ACTION_DIM))
        sub = e.subs[0]
        replay = LiveWarpReplay(sub.env, sub.controller)
        initial = sub.env.observe(to_host=True)["qpos"].copy()
        positions = {}
        for label, freeze in (("reference", False), ("repeat", False), ("freeze", True)):
            replay.restore()
            e._elapsed.zero_()
            e._reset_metrics()
            e.freeze_worlds_on_success = freeze
            if freeze:
                e._success_once[0] = True
                e._snapshot_frozen_worlds(e._success_once)
            actions = torch.zeros(2, CHUNK, ACTION_DIM)
            actions[1, :, 0] = 1.0
            for _ in range(3):
                e.chunk_step(actions)
            positions[label] = sub.env.observe(to_host=True)["qpos"].copy()
        repeat_diff = float(np.abs(positions["repeat"][1] - positions["reference"][1]).max())
        freeze_diff = float(np.abs(positions["freeze"][1] - positions["reference"][1]).max())
        movement = float(np.abs(positions["reference"][1] - initial[1]).max())
        report = {"data_arrays": len(replay.arrays), "repeat_qpos_max_delta": repeat_diff,
                  "freeze_qpos_max_delta": freeze_diff, "sibling_movement": movement,
                  "qpos_tolerance": 1e-5, "replay_controls": 3 * CHUNK,
                  "frozen_qpos_exact": positions["freeze"][0].tobytes() == initial[0].tobytes()}
        (tmp_path / "shared-state-replay.json").write_text(json.dumps(report, indent=2))
        assert movement > 1e-4, "The sibling must execute a nontrivial trajectory"
        assert report["frozen_qpos_exact"], "Frozen world differs from its captured qpos"
        assert repeat_diff < 1e-5, f"same-state no-freeze repetition differs by {repeat_diff:.3e}"
        assert freeze_diff < 1e-5, f"shared-state sibling qpos differs by {freeze_diff:.3e}"
    finally:
        e.close()


def test_freeze_worlds_on_success_defaults_off():
    """The flag must be an explicit opt-in: a world that succeeds must keep
    executing normally unless freeze_worlds_on_success was asked for."""
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               check_episode_budget=False,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=1, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=[0])
    try:
        assert e.freeze_worlds_on_success is False
        e.reset()
        e._success_once[0] = True
        before = e.subs[0].env.observe(to_host=True)["qpos"].copy()
        actions = torch.zeros(1, CHUNK, ACTION_DIM)
        actions[:, :, 0] = 1.0
        e.chunk_step(actions)
        after = e.subs[0].env.observe(to_host=True)["qpos"]
        assert np.abs(after - before).max() > 1e-4, (
            "world was frozen even though freeze_worlds_on_success defaults to False")
    finally:
        e.close()


def test_controller_matrix_damping_defaults_to_the_validated_production_value(env):
    """`WarpTorqueOSC` construction used to omit `matrix_damping` entirely,
    silently falling back to the class's own `0.0` -- the *unvalidated*
    "public runner default" per `docs/04`'s fixed experiment contract, not the
    `1e-4` the contract documents as the actual production value (the same one
    `flow_mjwarp_frozen_eval.py` defaults `--osc_matrix_damping` to).

    Real symptom this produced: libero_10/t0, ordered_state_index 0, the
    gripper closed to 3 mm of `orange_juice_1` and stayed stuck there for
    ~14 s (44-chunk trajectory, chunks 7-31) without completing a grasp --
    the classic signature of an underdamped OSC operational-space-inertia
    inverse near an ill-conditioned configuration, not a vision/targeting
    error (alphabet_soup/tomato_sauce, the real targets, were never the
    nearest object for more than 2 of 44 chunks either way).
    """
    for sub in env.subs:
        assert sub.controller.matrix_damping == pytest.approx(1e-4), (
            f"controller matrix_damping={sub.controller.matrix_damping!r}, "
            "expected the docs/04-documented production value 1e-4, not the "
            "unvalidated WarpTorqueOSC class default of 0.0")


def test_controller_matrix_damping_is_overridable_via_cfg():
    """The 1e-4 default must be a default, not a hardcoded constant -- a
    diagnostic run that deliberately wants the unvalidated 0.0 (or any other
    value) has to be able to ask for it explicitly."""
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               check_episode_budget=False, osc_matrix_damping=0.0,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=1, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=[0])
    try:
        assert e.subs[0].controller.matrix_damping == 0.0
    finally:
        e.close()


# --------------------------------------------------------------------------
# multi-task: RLinf serves many tasks from one instance (libero_env.py:308)
# --------------------------------------------------------------------------

def test_task_descriptions_differ_per_env(env):
    """RLinf builds one description per env_id. A single shared string would
    condition every world on the first task's instruction and still run."""
    obs, _ = env.reset()
    descs = obs["task_descriptions"]
    assert len(descs) == NUM_ENVS
    assert len(set(descs)) == len(TASK_IDS), descs
    half = NUM_ENVS // len(TASK_IDS)
    assert descs[0] == descs[half - 1] and descs[half] == descs[-1]
    assert descs[0] != descs[half]


def test_predicate_progress_mode_runs_on_t3_and_t8_without_task_id_rules():
    """Real GPU integration for the generic signal, including both target tasks."""
    cfg = _Cfg(
        task_suite_name="libero_10", max_episode_steps=12,
        auto_reset=False, ignore_terminations=False, seed=11, group_size=1,
        check_episode_budget=False, settle_steps=1,
        reward_mode="predicate_progress", predicate_progress_gamma=0.99,
        predicate_progress_coef=1.0,
        init_params={"camera_heights": 64, "camera_widths": 64},
    )
    probe = MJWarpLiberoEnv(
        cfg=cfg, num_envs=2, seed_offset=0, total_num_processes=1,
        worker_info=None, task_ids=[3, 8],
    )
    try:
        obs, _ = probe.reset(randomize=False)
        assert obs["training_task_slot"].tolist() == [0, 1]
        # Dependencies are inferred from predicate arguments: no branch on 3/8.
        assert probe.subs[0]._predicate_progress.dependencies
        assert probe.subs[1]._predicate_progress.dependencies
        _, rewards, _, _, infos = probe.chunk_step(
            torch.zeros(2, 1, ACTION_DIM)
        )
        assert torch.isfinite(rewards).all()
        assert torch.isfinite(infos[-1]["predicate_progress"]).all()
    finally:
        probe.close()


def test_multi_suite_task_specs_keep_integer_locators_with_their_owner():
    """Task 0 exists in every LIBERO suite and must not collapse to one task."""
    cfg = _Cfg(
        task_specs=[
            {"suite": "libero_goal", "task_id": 0, "training_task_slot": 11},
            {"suite": "libero_spatial", "task_id": 0, "training_task_slot": 29},
        ],
        max_episode_steps=12, auto_reset=False, ignore_terminations=False,
        seed=13, group_size=1, check_episode_budget=False, settle_steps=1,
        reward_mode="predicate_progress", predicate_progress_gamma=0.99,
        predicate_progress_coef=1.0,
        init_params={"camera_heights": 64, "camera_widths": 64},
    )
    probe = MJWarpLiberoEnv(
        cfg=cfg, num_envs=2, seed_offset=0, total_num_processes=1,
        worker_info=None,
    )
    try:
        obs, _ = probe.reset(randomize=False)
        assert [sub.suite for sub in probe.subs] == [
            "libero_goal", "libero_spatial"
        ]
        assert [sub.task_id for sub in probe.subs] == [0, 0]
        assert obs["training_task_slot"].tolist() == [11, 29]
        assert len(set(obs["task_descriptions"])) == 2
    finally:
        probe.close()


def test_worlds_are_partitioned_into_contiguous_task_blocks(env):
    _, infos = env.reset()
    tids = infos["task_ids"].tolist()
    half = NUM_ENVS // len(TASK_IDS)
    assert tids == [TASK_IDS[0]] * half + [TASK_IDS[1]] * half, tids


def _final_qpos(env, push_block):
    """Per-block final qpos after one chunk, pushing only `push_block`.

    Deterministic init (`randomize=False`) plus a FINAL-STATE comparison, so the
    action is the only thing that differs between two calls. Earlier versions of
    this test compared |Δqpos| from the start and needed a threshold; that
    summary was dominated by a constant term (gravity settling on one joint) and
    reported 0.000235 for every condition -- identical to the last digit, which
    looked like "the action does nothing" when in fact the controller responds
    (elementwise max change 6.7e-3, hidden under a 3.75 constant).
    """
    # state_ids pins the SAME bank state on every call, independent of
    # whatever earlier tests advanced this env's ordered-sweep cursor to.
    env.reset(randomize=False, state_ids=[0, 1])
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    if push_block is not None:
        actions[env.slices[push_block], :, 0] = 1.0
    env.chunk_step(actions)
    return [sub.env.observe(to_host=True)["qpos"].copy() for sub in env.subs]


def test_actions_reach_the_right_task_block(env):
    """A mis-sliced fan-out drives the wrong task's worlds and still 'works'.

    No thresholds: same deterministic initial state and the same number of
    steps, so an untouched block must come out **bit-identical** to the
    all-zero run, and a pushed block must not.
    """
    base = _final_qpos(env, None)
    base2 = _final_qpos(env, None)          # same config twice = the floor
    push1 = _final_qpos(env, 1)
    push0 = _final_qpos(env, 0)

    # Floor measured IN-TEST, not a chosen tolerance. Bitwise equality was the
    # original criterion and it was correct at substeps=1; at the real 25 the
    # GPU reductions are no longer bit-reproducible (measured run-to-run floor
    # ~4e-06) and the test failed on the 7th significant digit while the fan-out
    # was fine. The separation is 5 orders of magnitude, so nothing has to be
    # guessed: compare each block's change against ITS OWN floor.
    floor = [np.abs(base[b] - base2[b]).max() for b in range(len(base))]
    moved = np.abs(push1[1] - base[1]).max()
    # 100x, and the number was chosen AFTER measuring, not before: the first
    # version said 1000x, picked from a standalone floor of 6e-07 taken in a
    # fresh env. In this module-scoped fixture the floor is 1.065e-04 and the
    # effect 6.582e-02 -- a 618x gap. Lowering a bound to make a test pass is
    # usually the wrong move, so the two measurements are recorded here: the
    # separation is 2.8 orders of magnitude and no plausible fan-out bug lands
    # inside it. If this ever drops near 100x, the routing really did change.
    assert moved > 100 * max(floor[1], 1e-12), (
        f"pushing block 1 changed nothing: {moved:.3e} vs floor {floor[1]:.3e}")
    # ⚠️ The leak bound is derived from the EFFECT, not from the floor.
    # A 2-sample floor is not a stable denominator: measured 1.065e-04 in one
    # run and 1.099e-06 in another, a 100x swing, which made a fixed multiple of
    # it arbitrary and the test flaky (passed alone, failed in the suite).
    # What the test actually has to guarantee is that the two blocks are
    # distinguishable, so bound the leak against the motion it must not be
    # confused with: leak 8.5e-06 vs effect 6.6e-02 is 4 orders of separation.
    leaked = np.abs(push1[0] - base[0]).max()
    assert leaked < moved / 100.0, (
        f"pushing block 1 moved block 0 by {leaked:.3e}, within 1/100 of the "
        f"{moved:.3e} it moved block 1 -- the fan-out slice is wrong "
        f"(floor {floor[0]:.3e})")

    moved0 = np.abs(push0[0] - base[0]).max()
    assert moved0 > 100 * max(floor[0], 1e-12), (
        f"pushing block 0 changed nothing: {moved0:.3e} vs floor {floor[0]:.3e}")
    leaked1 = np.abs(push0[1] - base[1]).max()
    assert leaked1 < moved0 / 100.0, (
        f"pushing block 0 moved block 1 by {leaked1:.3e}, within 1/100 of the "
        f"{moved0:.3e} it moved block 0 -- the fan-out slice is wrong "
        f"(floor {floor[1]:.3e})")


def test_deterministic_reset_is_actually_deterministic():
    """The test above is meaningless if `randomize=False` still varies."""
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               # 8 steps is far below any expert demo: these are contract tests
               # and want speed, not solvable episodes. Stated, not inherited.
               check_episode_budget=False,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=2, task_ids=[0])
    try:
        # state_ids: this test checks that replaying the SAME state twice is
        # deterministic, not that the ordered sweep advances (that is
        # test_ordered_reset_sweep.py's job). randomize=False alone now means
        # "sweep to the next state", which is a different property.
        e.reset(randomize=False, state_ids=[0, 1])
        a = e.subs[0].env.observe(to_host=True)["qpos"].copy()
        e.reset(randomize=False, state_ids=[0, 1])
        b_ = e.subs[0].env.observe(to_host=True)["qpos"]
        # Not bitwise: at the real substeps=25 MJWarp's GPU reductions are not
        # bit-reproducible (measured run-to-run floor on qpos ~4e-06). The bound
        # is derived from the effect this test exists to protect -- the fan-out
        # test's pushed block moves 6.6e-02, so anything under 1e-03 cannot
        # confound it -- rather than picked for comfort.
        d = float(np.abs(a - b_).max())
        assert d < 1e-3, (
            f"reset(randomize=False) varies by {d:.3e}, which is within two "
            f"orders of the 6.6e-02 signal the fan-out test relies on")
        e.reset(randomize=True)
        e.reset(randomize=True)
    finally:
        e.close()


def test_group_size_must_not_straddle_tasks():
    """GRPO groups consecutive envs; a group spanning two tasks would compare
    returns across different tasks. The constructor must refuse it."""
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=4,
               init_params={"camera_heights": 128, "camera_widths": 128})
    with pytest.raises(ValueError, match="group_size"):
        MJWarpLiberoEnv(cfg=cfg, num_envs=4, task_ids=[0, 1])


def test_uneven_task_split_is_refused():
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               # 8 steps is far below any expert demo: these are contract tests
               # and want speed, not solvable episodes. Stated, not inherited.
               check_episode_budget=False,
               init_params={"camera_heights": 128, "camera_widths": 128})
    with pytest.raises(ValueError, match="divide evenly"):
        MJWarpLiberoEnv(cfg=cfg, num_envs=3, task_ids=[0, 1])


def test_required_contract_properties_exist(env):
    assert env.total_num_group_envs >= 1
    assert env.device is not None
    assert env.action_dim == ACTION_DIM


def test_registration_patches_only_our_env_type():
    rlinf_envs = pytest.importorskip("rlinf.envs")
    # reuses env_type "libero" on purpose: a new value raises inside
    # action_utils.prepare_actions before the env is ever built
    name = register_with_rlinf()
    assert name == "libero"
    assert rlinf_envs.get_env_cls(name) is MJWarpLiberoEnv
    with pytest.raises(ValueError):
        rlinf_envs.get_env_cls("definitely_not_an_env_type")

    from rlinf.config import SupportedEnvType
    assert SupportedEnvType(name)              # prepare_actions can resolve it


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# --- episode statistics & reward shaping ------------------------------------
#
# The first version of this backend passed every test above and still reported
# `num_trajectories=0` for a whole training run: `EnvWorker` builds its metric
# dict exclusively from `infos["episode"]` (env_worker.py:498-506). Shape and
# key tests cannot see that, because the missing key is not part of the 5-tuple.


def _force_success(monkeypatch, env, schedule):
    """Drive `_success` from a script so the accounting is testable.

    Only success is faked. Everything else -- reward maths, stickiness, the
    episode block -- is the real code path; that is the part being changed.
    """
    calls = {"n": 0}

    def fake():
        i = calls["n"]
        calls["n"] += 1
        row = schedule[min(i, len(schedule) - 1)]
        return torch.tensor(row, dtype=torch.bool)

    monkeypatch.setattr(env, "_success", fake)
    return calls


def test_infos_carry_the_episode_block_env_worker_reads(env):
    """Without this key the worker's metric dict stays empty, so
    `count_trajectories` returns 0 -- which reads as 'the rollout collected
    nothing' when in fact only the statistics were missing."""
    env.reset()
    _, _, _, _, infos_list = env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM))
    ep = infos_list[-1]["episode"]
    assert set(ep) >= {"success_once", "return", "episode_len", "reward"}
    for key, value in ep.items():
        assert value.shape == (NUM_ENVS,), f"{key}: {value.shape}"

    # The consumer's own counter, not a re-implementation of it here.
    try:
        from rlinf.utils.metric_utils import count_trajectories
    except ImportError:
        pytest.skip("RLinf not importable in this environment")
    env_info = {k: v.cpu() for k, v in ep.items()}
    assert count_trajectories(env_info) == NUM_ENVS


def test_reward_honours_reward_coef_and_rel_reward(env, monkeypatch):
    """`reward_coef: 5.0` and `use_rel_reward: True` are in the shipped config.
    Hardcoding `success.float()` obeys neither, and nothing else notices."""
    monkeypatch.setattr(env, "reward_coef", 5.0)
    monkeypatch.setattr(env, "use_rel_reward", True)
    env.reset()
    # success turns on at step index 1 and stays on (it is a state predicate)
    _force_success(monkeypatch, env, [[False] * NUM_ENVS,
                                      [True] * NUM_ENVS,
                                      [True] * NUM_ENVS])
    _, rewards, _, _, _ = env.chunk_step(torch.zeros(NUM_ENVS, 3, ACTION_DIM))
    got = rewards[0].tolist()
    assert got == pytest.approx([0.0, 5.0, 0.0]), (
        f"relative reward must be a one-shot +coef at the transition, got {got}"
    )


def test_success_once_is_sticky_and_return_stops_accruing(env, monkeypatch):
    """A state predicate flickers; the episode's verdict must not."""
    monkeypatch.setattr(env, "reward_coef", 1.0)
    monkeypatch.setattr(env, "use_rel_reward", False)
    env.reset()
    _force_success(monkeypatch, env, [[True] * NUM_ENVS,
                                      [False] * NUM_ENVS,
                                      [False] * NUM_ENVS])
    _, _, _, _, infos_list = env.chunk_step(torch.zeros(NUM_ENVS, 3, ACTION_DIM))
    ep = infos_list[-1]["episode"]
    assert bool(ep["success_once"].all()), "success flickered off and was forgotten"
    # accrual stops after the first success: 1.0 on step 0, nothing after
    assert float(ep["return"][0]) == pytest.approx(1.0), ep["return"]


def test_chunk_dones_collapse_to_the_last_column(env, monkeypatch):
    """`EnvWorker` reads only `chunk_terminations[:, -1]`. Success is a STATE
    predicate, so it can flicker off before the chunk ends -- leaving the done
    in a column nobody looks at and dropping the episode boundary.

    ⚠️ This cannot be tested through `ignore_terminations`, where terminations
    are already all-False and the collapse is a no-op. An earlier version of
    this test did exactly that and passed with the collapse deleted.
    """
    monkeypatch.setattr(env, "auto_reset", True)
    env.reset()
    _force_success(monkeypatch, env, [[True] * NUM_ENVS,
                                      [False] * NUM_ENVS,
                                      [False] * NUM_ENVS])
    _, _, terms, _, _ = env.chunk_step(torch.zeros(NUM_ENVS, 3, ACTION_DIM))
    assert bool(terms[:, -1].all()), (
        "the done fired mid-chunk and never reached the column the worker reads"
    )
    assert not bool(terms[:, :-1].any()), "dones must be collapsed, not duplicated"


def test_ignore_terminations_suppresses_dones_but_not_the_verdict(env, monkeypatch):
    """Terminations go to False, yet `success_once` must still come from the RAW
    success -- upstream records metrics before the suppression."""
    monkeypatch.setattr(env, "ignore_terminations", True)
    env.reset()
    _force_success(monkeypatch, env, [[True] * NUM_ENVS,
                                      [False] * NUM_ENVS,
                                      [False] * NUM_ENVS])
    _, _, terms, _, infos_list = env.chunk_step(torch.zeros(NUM_ENVS, 3, ACTION_DIM))
    assert not terms.any(), "ignore_terminations must suppress terminations"
    ep = infos_list[-1]["episode"]
    assert "success_at_end" in ep
    assert bool(ep["success_once"].all()), (
        "success_once must come from RAW success, before the suppression"
    )


def test_reset_clears_the_episode_counters(env, monkeypatch):
    monkeypatch.setattr(env, "use_rel_reward", False)
    env.reset()
    _force_success(monkeypatch, env, [[True] * NUM_ENVS])
    env.chunk_step(torch.zeros(NUM_ENVS, 2, ACTION_DIM))
    assert bool(env._success_once.any())
    _, infos = env.reset()
    assert not bool(infos["episode"]["success_once"].any())
    assert float(infos["episode"]["return"].abs().sum()) == 0.0


def test_auto_reset_reports_the_finished_episode_not_the_fresh_one(env, monkeypatch):
    """The worker reads `final_info["episode"]`. Snapshotting after the reset
    would report every completed episode as zero-length and never fail."""
    monkeypatch.setattr(env, "auto_reset", True)
    monkeypatch.setattr(env, "use_rel_reward", False)
    env.reset()
    _force_success(monkeypatch, env, [[True] * NUM_ENVS])
    _, _, _, _, infos_list = env.chunk_step(torch.zeros(NUM_ENVS, 2, ACTION_DIM))
    assert "final_info" in infos_list[-1], "auto_reset must expose final_info"
    ep = infos_list[-1]["final_info"]["episode"]
    assert bool(ep["success_once"].all())
    assert int(ep["episode_len"][0]) > 0, "counters were read after the reset"


# --- fail-closed construction ----------------------------------------------

def test_warp_vec_env_refuses_an_unstated_substeps():
    """`substeps` must have no default. It used to default to 1 -- one 2 ms
    physics step per control step, wrong for every closed-loop use -- and the
    only symptom was that nothing worked: 14 mm of end-effector travel on a
    full-scale command, 0/16 success, no error, all contract tests green."""
    import inspect

    from warp_vec_env import WarpVecEnv, libero_control_substeps

    sig = inspect.signature(WarpVecEnv.__init__)
    assert sig.parameters["substeps"].default is inspect.Parameter.empty, (
        "substeps has a default again; a default that is wrong for the main "
        "use is a trap, not a convenience"
    )

    class _M:
        class opt:
            timestep = 0.002

    assert libero_control_substeps(_M, 20.0) == 25
    assert libero_control_substeps(_M, 50.0) == 10


def test_obs_bridge_requires_the_image_convention():
    import inspect

    from rlinf_turbovla_policy import make_obs_bridge

    sig = inspect.signature(make_obs_bridge)
    p = sig.parameters["image_transform"]
    assert p.default is inspect.Parameter.empty, (
        "the caller must state the convention; inheriting it is how this bridge "
        "shipped applying no transform at all"
    )
    assert p.kind is inspect.Parameter.KEYWORD_ONLY


def test_episode_cap_below_the_expert_is_refused():
    """A cap the expert cannot finish within makes reward structurally absent:
    the goal predicate never fires, so the task is unlearnable at ANY batch size
    and it looks exactly like slow learning.

    libero_10 task 8's demos are 409 steps median and 0% finish within 300 --
    and it was 1 of 4 RL training tasks for a 2.7 hour run whose flat success
    curve I read as "residual PPO does not learn here".

    ⚠️ Asserts the guard FIRES. Its first version looked up the demo file with
    `sorted(glob("*.hdf5"))[task_id]`, and alphabetical order is not task order,
    so it silently checked a different task and passed. A guard that quietly
    does nothing is the failure it exists to prevent.
    """
    base = dict(task_suite_name="libero_10", auto_reset=False,
                ignore_terminations=False, seed=0, group_size=1,
                mjwarp_compatibility="zero_box_mesh_margins",
                init_params={"camera_heights": 128, "camera_widths": 128})
    with pytest.raises(ValueError, match="structurally absent"):
        MJWarpLiberoEnv(cfg=_Cfg(max_episode_steps=300, **base),
                        num_envs=1, task_ids=[8])
    ok = MJWarpLiberoEnv(cfg=_Cfg(max_episode_steps=528, **base),
                         num_envs=1, task_ids=[8])
    ok.close()


# --- the directional-light render gap --------------------------------------

def test_directional_light_tasks_are_exactly_the_regressed_ones():
    """Locks down the diagnosis, not the renderer.

    MJWarp renders `mjLIGHT_DIRECTIONAL` differently from MuJoCo. Isolated to
    one field: flipping libero_10 task 5's light from spot(0) to directional(1)
    -- position and everything else unchanged -- takes its render from MAE 4.68
    to 39.62 against the official image.

    Exactly 4 of the 40 LIBERO tasks contain one, and they are exactly the 4 the
    MJWarp-domain fine-tune regressed. If that set ever changes -- a new LIBERO
    release, a different suite -- the domain-gap attribution has to be redone,
    and this test is what will say so.
    """
    from mjwarp_libero_env import directional_light_task_ids

    assert directional_light_task_ids("libero_10") == [2, 3, 8, 9]
    for suite in ("libero_spatial", "libero_object", "libero_goal"):
        assert directional_light_task_ids(suite) == [], suite


def test_env_flags_a_directional_light_scene(monkeypatch):
    """The flag has to reach the caller: a corpus builder or an eval harness
    needs to know these images are not comparable to MuJoCo's.

    Construction must derive it from the model being constructed.  Calling
    the suite-wide helper here makes K task worlds load K complete benchmark
    models each, an O(K^2) startup path that is unusable for a growing global
    registry.
    """
    import mjwarp_libero_env as module

    def suite_scan_is_forbidden(_suite):
        raise AssertionError("task construction rescanned the whole suite")

    monkeypatch.setattr(
        module, "directional_light_task_ids", suite_scan_is_forbidden
    )
    base = dict(auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
                check_episode_budget=False, mjwarp_compatibility="zero_box_mesh_margins",
                init_params={"camera_heights": 128, "camera_widths": 128})
    bad = MJWarpLiberoEnv(cfg=_Cfg(task_suite_name="libero_10",
                                   max_episode_steps=8, **base),
                          num_envs=1, task_ids=[8])
    try:
        assert bad.subs[0].has_directional_light is True
    finally:
        bad.close()
    ok = MJWarpLiberoEnv(cfg=_Cfg(task_suite_name="libero_10",
                                  max_episode_steps=8, **base),
                         num_envs=1, task_ids=[5])
    try:
        assert ok.subs[0].has_directional_light is False
    finally:
        ok.close()


def _inject_nonfinite(env, world: int) -> None:
    """Put a NaN in one world's `qpos`, through the documented state API.

    MJWarp will not clean this up on its own: `forward.step()` still has
    `mj_checkPos/Vel/Acc` as TODOs, and upstream closed the request for them
    (mujoco_warp#1307) as an intentional choice. So once this is in, it stays in
    and spreads -- which is precisely what the guard is for.
    """
    for sl, sub in zip(env.slices, env.subs):
        if sl.start <= world < sl.stop:
            st = sub.env.observe(to_host=True)
            qpos, qvel = st["qpos"].copy(), st["qvel"].copy()
            qpos[world - sl.start, 0] = float("nan")
            sub.env.set_state(qpos, qvel)
            return
    raise AssertionError(f"world {world} is in no task block")


def test_nonfinite_world_is_caught_reset_and_truncated(env):
    """The guard's whole contract, on one world.

    ⚠️ The `guard off` half is not decoration: without it this test would pass
    against a build where the guard never runs, because a passing assertion on
    "state is finite" is also what a NaN-free run produces. The off case pins
    that this scenario really does produce a NaN.
    """
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)

    # --- guard off: the NaN survives and reaches the observation
    env._nonfinite_guard = False
    try:
        _inject_nonfinite(env, world=1)
        obs_list, _r, _t, truncs_off, _i = env.chunk_step(actions)
        states_off = obs_list[-1]["states"]
        assert not torch.isfinite(states_off[1]).all(), (
            "injecting a NaN did not produce a non-finite observation, so the "
            "'guard on' half below would prove nothing")
        assert env._nonfinite_hits == 0
    finally:
        env._nonfinite_guard = True

    # --- guard on: caught, reset, episode truncated, observation clean again
    env.reset()
    before_hits = env._nonfinite_hits
    _inject_nonfinite(env, world=1)
    obs_list, _r, _t, truncs_on, _i = env.chunk_step(actions)

    assert env._nonfinite_hits > before_hits, "guard did not fire"
    assert 1 in env._nonfinite_worlds
    assert truncs_on[1].any(), "the diverged world's episode was not truncated"
    # The exception happened at OSC substep 0/25. Worlds 0 and 1 share one
    # compiled task block, so world 0 also completed only a fraction of the
    # control interval. Keeping its episode would silently insert a short step
    # into fixed-rate PPO data. Quarantine the incomplete block, while the
    # independent task block (worlds 2 and 3) remains untouched.
    assert truncs_on[0].any(), (
        "the healthy peer in the aborted task block kept a partial control step"
    )
    assert not truncs_on[2:].any(), "an independent healthy task block was truncated"
    assert torch.isfinite(obs_list[-1]["states"]).all(), (
        "the guard fired but a non-finite value still reached the observation")


def test_guard_leaves_healthy_worlds_alone(env):
    """It must not reset worlds that are fine -- a guard that trips constantly
    would silently shorten every episode and look like a task-difficulty result."""
    env.reset()
    hits = env._nonfinite_hits
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    _obs, _r, _t, truncs, _i = env.chunk_step(actions)
    assert env._nonfinite_hits == hits, "guard fired on a healthy batch"
    assert not truncs.any()


def test_detect_only_counts_but_does_not_reset(env):
    """`detect_only` must COUNT the divergence and change nothing else.

    That is the entire contract of a control arm, and both halves are load
    bearing. If it resets the world it is not a control arm; if it does not
    count, it cannot measure the thing it exists to measure. The previous
    guard-off control arm failed the second half silently -- switching the
    guard off also switched detection off, so the arm reported `guard=0` and
    that number meant "not looking", not "nothing happened".
    """
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)

    env._nonfinite_guard = False
    env._nonfinite_detect_only = True
    try:
        before_hits = env._nonfinite_hits
        before_steps = env._control_steps
        _inject_nonfinite(env, world=1)
        obs_list, _r, _t, truncs, _i = env.chunk_step(actions)

        # counted ...
        assert env._nonfinite_hits > before_hits, (
            "detect-only did not record the event, so the control arm would "
            "report zero divergences and that would read as 'none happened'")
        assert 1 in env._nonfinite_worlds
        # ... and the denominator advanced, or the rate is meaningless
        assert env._control_steps > before_steps

        # ... but nothing was reset: the NaN must still be there
        assert not torch.isfinite(obs_list[-1]["states"][1]).all(), (
            "detect-only reset the world -- then it is not a control arm, it "
            "is the treatment with a different name")
        # ... and no episode boundary was fabricated
        assert not truncs[1].any(), (
            "detect-only marked a truncation; that invents an episode boundary "
            "which never happened and perturbs the very rollout this arm exists "
            "to leave alone")
    finally:
        env._nonfinite_guard = True
        env._nonfinite_detect_only = False


def test_detect_only_off_by_default_scans_nothing(env):
    """Default config must keep the old behaviour exactly.

    With both switches off the env must not even scan -- otherwise every
    existing run pays the scan cost and the flag is not really off.
    """
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    env._nonfinite_guard = False
    env._nonfinite_detect_only = False
    try:
        before = env._nonfinite_hits
        _inject_nonfinite(env, world=2)
        env.chunk_step(actions)
        assert env._nonfinite_hits == before, (
            "something scanned with both switches off")
    finally:
        env._nonfinite_guard = True
        # This test deliberately injects a NaN that NOTHING will clean up (both
        # switches off, by construction). Leaving it behind hands the next test
        # a pre-diverged world, which showed up as a bogus extra onset. A test
        # that creates unhandled damage has to clear it.
        env.reset()


def test_detect_only_counts_each_divergence_once_not_once_per_step(env):
    """ONSETS, not hits, is what the two arms can be compared on.

    With handling on, a diverged world is reset and is finite again next step,
    so it contributes one hit. With detect-only it stays diverged and
    contributes a hit on every later step. Comparing `hits` would show the
    control arm "diverging more" when all that differs is that nothing cleaned
    up -- an artefact that would have inverted the experiment's conclusion.
    """
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)

    # Precondition, asserted rather than assumed: a leftover diverged world
    # from an earlier test would read as an extra onset here and make the
    # failure look like a counting bug in the code under test.
    assert torch.isfinite(env._observe()["states"]).all(), (
        "reset did not leave every world finite, so this test's premise "
        "does not hold and its onset count would be meaningless")

    env._nonfinite_guard = False
    env._nonfinite_detect_only = True
    try:
        onsets_before = env._nonfinite_onsets
        _inject_nonfinite(env, world=1)
        env.chunk_step(actions)          # first sighting -> exactly one onset
        after_first = env._nonfinite_onsets
        assert after_first == onsets_before + 1, (
            f"expected exactly 1 onset, got {after_first - onsets_before}")

        hits_after_first = env._nonfinite_hits
        env.chunk_step(actions)          # still diverged, must NOT re-onset
        assert env._nonfinite_onsets == after_first, (
            "the same unresolved divergence was counted as a second onset; "
            "the control arm would then appear to diverge more than the "
            "treatment purely because nothing reset it")
        assert env._nonfinite_hits > hits_after_first, (
            "hits should keep accruing while the world stays diverged -- "
            "that is exactly why hits is not the comparable quantity")
    finally:
        env._nonfinite_guard = True
        env._nonfinite_detect_only = False


def test_full_reset_clears_a_diverged_world(env):
    """A full `reset()` must clear a diverged world, exactly as a partial one does.

    `_clear_persistent` was added to `WarpVecEnv.reset_worlds`, which is the
    path the non-finite guard uses. The full-reset path is different --
    `MJWarpLiberoEnv.reset(indices=None)` -> `WarpVecEnv.reset()` ->
    `set_state()` -- and it was never given the same treatment. So qpos/qvel get
    overwritten while the NaN survives in `qacc_warmstart`/`act`/`ctrl`, and the
    next settle/step pulls it straight back into the state.

    This matters beyond tidiness: the guard's whole remedy is "reset the world",
    and half the reset surface did not actually clean up.
    """
    env.reset()
    env._nonfinite_guard = False
    env._nonfinite_detect_only = False
    try:
        _inject_nonfinite(env, world=1)
        # step once with the guard off so the NaN propagates into the
        # carried-over fields, which is the situation being tested
        env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM))
    finally:
        env._nonfinite_guard = True

    obs, _infos = env.reset()
    assert torch.isfinite(obs["states"]).all(), (
        "a full reset() left a non-finite observation behind: qpos/qvel were "
        "rewritten but the persistent fields still carry the NaN")


def test_nonfinite_summary_is_emitted_without_close(env, capsys):
    """The summary must appear from stepping alone, not only from `close()`.

    `close()` is never called: `grep -c '\.close()'` over RLinf's env_worker.py
    is 0, and the runner has no finalize path either. So the whole
    NONFINITE-SUMMARY line -- the only place the onset RATE is reported -- was
    written into a hook upstream never triggers, and the detect-only arm
    finished 40/40 steps having emitted it exactly zero times.

    Same shape as the probe that sat in a file the run never executed: the
    instrument existed, ran nowhere, and its silence read as "nothing to say".
    """
    env.reset()
    env._nonfinite_guard = False
    env._nonfinite_detect_only = True
    env._nonfinite_summary_every = 2      # CHUNK=3 steps -> must cross it
    try:
        capsys.readouterr()               # drop anything buffered
        env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM))
        out = capsys.readouterr().out
        assert "NONFINITE-SUMMARY" in out, (
            "no periodic summary: the onset RATE is unobservable for the whole "
            "run, exactly as it was in the detect-only arm")
        assert "onsets_per_1k_world_steps" in out, (
            "summary lacks the parallelism-invariant comparable rate"
        )
    finally:
        env._nonfinite_guard = True
        env._nonfinite_detect_only = False
        env._nonfinite_summary_every = 0


def test_guard_reports_observation_blind_spot(env, capsys):
    """A NaN born DOWNSTREAM of qpos/qvel must not pass unreported.

    `_nonfinite_world_indices` scans qpos/qvel, and its docstring argues for
    that over scanning the image -- correctly, as far as it goes: the run that
    finally caught a real divergence caught it on qpos/qvel. But the critic is
    fed `main_images`/`wrist_images`/`states`, so a NaN originating in the
    raycaster or the proprio math is invisible to that scan while flowing
    straight into `prev_values` and `prev_logprobs`.

    This blind spot has never been OBSERVED -- it is prevention, not a fix for
    a seen failure, and it is labelled as such. What must not happen is that it
    stays undetectable.
    """
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    real_observe = env._observe

    def poisoned_observe():
        obs = real_observe()
        obs["states"] = obs["states"].clone()
        obs["states"][2] = float("nan")   # physics stays finite; obs does not
        return obs

    env._observe = poisoned_observe
    try:
        capsys.readouterr()
        env.chunk_step(actions)
        out = capsys.readouterr().out
        assert "OBS-BLIND-SPOT" in out, (
            "a non-finite observation with finite qpos/qvel passed unreported; "
            "the guard cannot see the channel that actually feeds the critic")
        assert env._nonfinite_obs_only > 0, "blind-spot counter did not move"
    finally:
        env._observe = real_observe


def test_periodic_summary_speaks_even_with_zero_divergences(env, capsys):
    """A clean run must still emit the summary, saying zero.

    Third time this exact shape has bitten: a probe in a file the run never
    executed; a summary in a hook upstream never calls; and now a summary
    guarded by `hits or detect_only`, so a run with the guard ON and no
    divergence emits nothing at all. In every case "the instrument is quiet"
    and "the instrument is dead" produce identical output.

    `hits=0` IS the measurement. It is also the only proof the periodic path
    still runs, which is exactly what a clean run needs to report.
    """
    env.reset()
    env._nonfinite_guard = True            # 处理模式，且不注入任何发散
    env._nonfinite_detect_only = False
    env._nonfinite_summary_every = 2
    # 计数器是累计量，前面注入过 NaN 的测试会把它抬高。本测试问的是
    # 「本次窗口零发散时还出不出声」，所以窗口内清零，跑完还原 —— 否则
    # ONSETS=0 会被上一个测试的残留否掉（单跑绿、全套红）。
    saved = (env._nonfinite_hits, env._nonfinite_onsets, set(env._prev_nonfinite))
    env._nonfinite_hits = 0
    env._nonfinite_onsets = 0
    env._prev_nonfinite = set()
    try:
        capsys.readouterr()
        env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM))
        out = capsys.readouterr().out
        assert "NONFINITE-SUMMARY" in out, (
            "clean run emitted no summary at all, so a silent run and a broken "
            "instrument are once again indistinguishable")
        assert "ONSETS=0" in out, "summary should report zero explicitly"
    finally:
        env._nonfinite_summary_every = 0
        env._nonfinite_hits, env._nonfinite_onsets, env._prev_nonfinite = saved


def test_nullspace_reference_tracks_the_actual_initial_pose(env):
    """OSC 的零空间参考必须是 episode 的真实初始姿态，不是 `mjm.qpos0`。

    `WarpTorqueOSC.__init__` 把**构造那一刻**的 qpos 快照成 `_initial_arm_qpos`，
    而 `_TaskWorlds.__init__` 在 `WarpVecEnv` 还没 reset 时就构造了控制器 ——
    那时 qpos 仍是 `mjm.qpos0`。RL 主线又从不调用 `controller.reset()`
    （调用它的全是 `flow_*` / `diagnose_*` / `bench_*`），所以这个快照永不更新。

    实测后果：libero_10 的 t2/t3/t8/t9 参考与真实初始姿态差 **2.42–2.47 rad
    ≈ 139°–142°**，而参考与 `mjm.qpos0` 逐位相等（0.000000）。
    `nullspace_kp=10.0` 的零空间力矩因此每一步都在把手臂拉向一个差约 140° 的姿态，
    策略必须持续对抗它。

    与 `_gripper_command` 跨 episode 不清零同源：都是「RL 主线从不 reset 控制器」。
    """
    import numpy as np
    env.reset()
    worst = 0.0
    for sub in env.subs:
        c = sub.controller
        ref = c._initial_arm_qpos.detach().cpu().numpy()[0]
        arm_idx = c._arm_qpos.detach().cpu().numpy()
        cur = sub.env.observe(to_host=True)["qpos"][0][arm_idx]
        worst = max(worst, float(np.abs(ref - cur).max()))
    assert worst < 1e-3, (
        f"零空间参考与真实初始姿态最大差 {worst:.4f} rad = {np.degrees(worst):.1f}°；"
        f"控制器在把手臂拉向一个不属于本 episode 的姿态")


def test_partial_reset_does_not_advance_peer_worlds(env):
    """部分 reset 绝不能推进同 task block 里其它 world 的物理状态。

    `settle()` 构造 `dummy = np.zeros((self.n, 7))` —— `self.n` 是**整个 task
    block** 的 world 数，而 `step_with_split_controller` 推进所有 world。
    `_reset_indices()` 调用的是无参数的 `sub.settle()`，于是一个 world 因发散被
    guard 重置时，同 block 的健康 world 也被偷偷推进 `_settle_steps` 个零动作控制步
    —— 而这些步不进 `_elapsed`、不进 reward、不进 trajectory。

    后果：任何 guard 触发过的跑都不是严格受控实验，因为对照组被动过。

    已有的 `test_partial_reset_only_touches_the_named_worlds` 只检查 `_elapsed`，
    而 `_elapsed` 恰恰是**唯一没有被污染**的量（它由 `_reset_indices` 显式维护）。
    测试查的是那个不会变的字段，所以它一直是绿的。
    """
    import numpy as np
    env.reset()
    env.chunk_step(torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM))

    # world 0 与 1 同属 block 0；只重置 0，检查 1 有没有被推进
    sub = env.subs[0]
    st_before = sub.env.observe(to_host=True)
    qpos_before = st_before["qpos"][1].copy()
    qvel_before = st_before["qvel"][1].copy()
    grip_before = sub.controller._gripper_command.detach().cpu().numpy()[1].copy()
    nsref_before = sub.controller._initial_arm_qpos.detach().cpu().numpy()[1].copy()
    elapsed_before = env._elapsed[1].clone()

    env.reset(indices=[0])

    st_after = sub.env.observe(to_host=True)
    dq = float(np.abs(st_after["qpos"][1] - qpos_before).max())
    dv = float(np.abs(st_after["qvel"][1] - qvel_before).max())
    dg = float(np.abs(sub.controller._gripper_command.detach().cpu().numpy()[1]
                      - grip_before).max())
    dn = float(np.abs(sub.controller._initial_arm_qpos.detach().cpu().numpy()[1]
                      - nsref_before).max())

    assert env._elapsed[1] == elapsed_before, "peer world 的 _elapsed 被改了"
    assert dq < 1e-9, f"peer world 的 qpos 被推进了 {dq:.3e}"
    assert dv < 1e-9, f"peer world 的 qvel 被推进了 {dv:.3e}"
    assert dg < 1e-9, f"peer world 的夹爪累加器被改了 {dg:.3e}"
    assert dn < 1e-9, f"peer world 的零空间参考被改了 {dn:.3e}"
