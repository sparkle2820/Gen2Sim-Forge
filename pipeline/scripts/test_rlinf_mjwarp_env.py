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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("mujoco_warp")
pytest.importorskip("libero")
if not torch.cuda.is_available():
    pytest.skip("MJWarp needs a GPU", allow_module_level=True)

from rlinf_mjwarp_env import MJWarpLiberoEnv, register_with_rlinf  # noqa: E402

NUM_ENVS, CHUNK, ACTION_DIM = 4, 3, 7
TASK_IDS = [0, 1]          # two tasks -> exercises the K-way partition


class _Cfg(dict):
    """OmegaConf-ish: RLinf passes a DictConfig, which supports both."""
    __getattr__ = dict.get


@pytest.fixture(scope="module")
def env():
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=NUM_ENVS, seed_offset=0,
                        total_num_processes=1, worker_info=None, task_ids=TASK_IDS)
    yield e
    e.close()


def test_reset_returns_rlinf_observation_keys(env):
    """These exact keys are what every RLinf model adapter reads; renaming one
    would fail deep inside a policy rather than here."""
    obs, infos = env.reset()
    assert set(obs) == {"main_images", "wrist_images", "states", "task_descriptions"}
    assert obs["main_images"].shape[0] == NUM_ENVS
    assert obs["wrist_images"].shape[0] == NUM_ENVS
    assert obs["states"].shape == (NUM_ENVS, 8), obs["states"].shape
    assert len(obs["task_descriptions"]) == NUM_ENVS
    assert isinstance(obs["task_descriptions"][0], str)
    assert "success" in infos


def test_chunk_step_returns_the_five_tuple_per_step(env):
    env.reset()
    actions = torch.zeros(NUM_ENVS, CHUNK, ACTION_DIM)
    obs_list, rewards, terms, truncs, infos_list = env.chunk_step(actions)
    assert len(obs_list) == CHUNK and len(infos_list) == CHUNK
    assert rewards.shape == (NUM_ENVS, CHUNK)
    assert terms.shape == (NUM_ENVS, CHUNK) and terms.dtype == torch.bool
    assert truncs.shape == (NUM_ENVS, CHUNK) and truncs.dtype == torch.bool
    assert set(obs_list[-1]) == {"main_images", "wrist_images", "states",
                                 "task_descriptions"}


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
    env.reset(randomize=False)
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
    push1 = _final_qpos(env, 1)
    push0 = _final_qpos(env, 0)

    assert not np.array_equal(push1[1], base[1]), "pushing block 1 changed nothing"
    assert np.array_equal(push1[0], base[0]), (
        "pushing block 1 also moved block 0 -- the fan-out slice is wrong")
    assert not np.array_equal(push0[0], base[0]), "pushing block 0 changed nothing"
    assert np.array_equal(push0[1], base[1]), (
        "pushing block 0 also moved block 1 -- the fan-out slice is wrong")


def test_deterministic_reset_is_actually_deterministic():
    """The test above is meaningless if `randomize=False` still varies."""
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=8,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               init_params={"camera_heights": 128, "camera_widths": 128})
    e = MJWarpLiberoEnv(cfg=cfg, num_envs=2, task_ids=[0])
    try:
        e.reset(randomize=False)
        a = e.subs[0].env.observe(to_host=True)["qpos"].copy()
        e.reset(randomize=False)
        b_ = e.subs[0].env.observe(to_host=True)["qpos"]
        assert np.array_equal(a, b_)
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
