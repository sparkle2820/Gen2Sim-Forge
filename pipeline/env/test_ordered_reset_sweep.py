#!/usr/bin/env python3
"""An ordered initial-state sweep must actually sweep.

`reset(randomize=False)` used to compute `arange(N) % n_bank`, which is always
states `0..N-1` no matter how many times it is called.  In the production
evaluation each sub owns `total_envs / ranks / tasks` worlds -- two -- so a
five-epoch run reported "20 episodes per task" that were **two distinct initial
conditions replayed ten times**.  The denominator said 20, the independent
sample size was 2.

That is worse than the random sampling it replaced, and it is invisible: the
score simply comes out high if the first couple of states happen to be easy, and
the Wilson interval printed next to it silently assumes 20 independent draws.

The cursor makes consecutive resets continue where the last one stopped.  This
test pins the property the evaluation depends on -- *k resets of N worlds visit
k*N distinct states while the bank lasts* -- rather than the implementation.

No GPU: the sweep is index arithmetic on the init-state bank, and mocking it
away would leave nothing under test.  A tiny stand-in for `WarpVecEnv` carrying
only the two attributes the logic reads keeps this runnable anywhere.
"""

from __future__ import annotations

import os
import sys

# Source-scanning guard tests must locate their subject through the module
# registry, not by assuming it is a sibling file: this test and the env it
# scans stopped sharing a directory in the 2026-09-04 split.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _modpath_setup, find_module as _find  # noqa: E402
_modpath_setup()

import numpy as np
import pytest


class _Sweeper:
    """Only the state `reset`'s index arithmetic touches.

    `sweep_offset` / `sweep_stride` are what make the sweep disjoint ACROSS
    workers.  Without them every rank builds its own env with its own cursor
    starting at zero, so all of them walk the same states.
    """

    def __init__(self, n_worlds: int, bank: int, sweep_offset: int = 0,
                 sweep_stride: int = 0):
        self.N = n_worlds
        self.n_bank = bank
        self._sweep_offset = int(sweep_offset)
        self._sweep_stride = int(sweep_stride) or n_worlds
        self._reset_cursor = 0
        self._rng = np.random.default_rng(0)

    def ordered_indices(self, advance: bool = True) -> list:
        base = self._sweep_offset + self._reset_cursor
        idx = (base + np.arange(self.N)) % self.n_bank
        if advance:
            self._reset_cursor += self._sweep_stride
        return [int(x) for x in idx]

    def legacy_indices(self) -> list:
        """The behaviour this test exists to forbid."""
        return [int(x) for x in (np.arange(self.N) % self.n_bank)]

    def explicit_indices(self, ids) -> list:
        """Mirrors `WarpVecEnv.reset(state_ids=...)`: bypasses the cursor
        entirely, does not read or move it."""
        return [int(x) for x in (np.asarray(ids, dtype=np.int64) % self.n_bank)]


def _fleet(n_ranks: int, worlds_per_rank: int, bank: int) -> list:
    """The sweepers a `n_ranks`-way evaluation builds, configured as production does."""
    stride = n_ranks * worlds_per_rank
    return [_Sweeper(worlds_per_rank, bank, sweep_offset=r * worlds_per_rank,
                     sweep_stride=stride)
            for r in range(n_ranks)]


def test_five_epochs_of_two_worlds_visit_ten_distinct_states():
    """The exact production shape: 2 worlds per task, 5 epochs, a 50-state bank."""
    sweeper = _Sweeper(n_worlds=2, bank=50)
    visited = [i for _ in range(5) for i in sweeper.ordered_indices()]
    assert visited == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert len(set(visited)) == 10, "an ordered sweep must not replay states"


def test_the_legacy_behaviour_would_replay_the_same_two_states():
    """Pin the defect so the test above cannot pass for the wrong reason."""
    sweeper = _Sweeper(n_worlds=2, bank=50)
    visited = [i for _ in range(5) for i in sweeper.legacy_indices()]
    assert visited == [0, 1] * 5
    assert len(set(visited)) == 2, (
        "if this ever changes, the regression above needs rewriting"
    )


@pytest.mark.parametrize("n_worlds,epochs", [(1, 20), (2, 10), (4, 5), (20, 1)])
def test_twenty_episodes_are_twenty_distinct_states(n_worlds, epochs):
    """However the 20 episodes are split into worlds and epochs."""
    sweeper = _Sweeper(n_worlds=n_worlds, bank=50)
    visited = [i for _ in range(epochs) for i in sweeper.ordered_indices()]
    assert len(visited) == 20
    assert len(set(visited)) == 20


def test_the_sweep_wraps_instead_of_running_off_the_bank():
    sweeper = _Sweeper(n_worlds=8, bank=10)
    first = sweeper.ordered_indices()
    second = sweeper.ordered_indices()
    assert first == [0, 1, 2, 3, 4, 5, 6, 7]
    assert second == [8, 9, 0, 1, 2, 3, 4, 5]
    assert all(0 <= i < 10 for i in first + second)


def test_a_sweep_longer_than_the_bank_reuses_states_rather_than_failing():
    """Reuse is acceptable and must be visible; silently truncating is not."""
    sweeper = _Sweeper(n_worlds=3, bank=4)
    visited = [i for _ in range(4) for i in sweeper.ordered_indices()]
    assert len(visited) == 12
    assert set(visited) == {0, 1, 2, 3}


def test_the_real_env_uses_the_cursor():
    """Guard against the cursor being dropped from `WarpVecEnv.reset` itself."""
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    src = open(_find("warp_vec_env.py"), encoding="utf-8").read()
    body = src[src.index("    def reset(self, *, randomize"):]
    body = body[: body.index("\n    def ", 1)]
    assert "_reset_cursor" in body, (
        "the ordered branch of WarpVecEnv.reset no longer advances a cursor; "
        "it is back to replaying states 0..N-1 on every reset"
    )
    assert "arange(self.N) % n_bank" not in body


# ---------------------------------------------------------------------------
# Across workers, not just within one.
#
# Each RLinf rank builds its OWN `MJWarpLiberoEnv`, hence its own `WarpVecEnv`,
# hence its own cursor starting at zero.  Fixing the within-worker cursor made
# one rank sweep 0..9 instead of replaying 0..1 -- and left the second rank
# sweeping 0..9 as well.  The four-suite evaluation of 2026-08-27 therefore
# reported 20 episodes per task that were 10 distinct initial states run twice,
# and 400 per suite that were 100 states run four times (two ranks x two
# passes).  The point estimates survive that; the Wilson intervals printed
# beside them do not, because they assume the nominal denominator.
#
# `seed_offset` and `total_num_processes` already carry the identity needed:
# RLinf passes `seed_offset = rank * stage_num + stage_id` (a unique global
# worker index) and `total_num_processes = world_size * stage_num`.
# ---------------------------------------------------------------------------


def test_two_ranks_of_two_worlds_cover_twenty_distinct_states():
    """The exact production shape: 2 ranks x 2 worlds x 5 epochs on a 50 bank."""
    fleet = _fleet(n_ranks=2, worlds_per_rank=2, bank=50)
    visited = [i for _ in range(5) for sweeper in fleet
               for i in sweeper.ordered_indices()]
    assert len(visited) == 20
    assert len(set(visited)) == 20, (
        "two ranks are walking the same states; the evaluation's nominal 20 "
        "episodes per task are fewer independent draws than that"
    )
    assert sorted(visited) == list(range(20))


def test_the_unfixed_behaviour_would_have_every_rank_replay_the_same_states():
    """Pin the defect, so the test above cannot pass for the wrong reason."""
    fleet = [_Sweeper(2, 50) for _ in range(2)]          # no offset, no stride
    visited = [i for _ in range(5) for sweeper in fleet
               for i in sweeper.ordered_indices()]
    assert len(visited) == 20
    assert len(set(visited)) == 10, (
        "if this changes, the regression above needs rewriting"
    )
    # Every state appears exactly twice: one visit per rank.
    assert all(visited.count(state) == 2 for state in set(visited))


@pytest.mark.parametrize("n_ranks,worlds,epochs", [
    (1, 4, 5), (2, 2, 5), (4, 1, 5), (2, 4, 5), (4, 2, 10),
])
def test_a_fleet_covers_exactly_the_episodes_it_claims(n_ranks, worlds, epochs):
    """However the episodes are split across ranks, worlds and epochs."""
    total = n_ranks * worlds * epochs
    fleet = _fleet(n_ranks, worlds, bank=100)
    visited = [i for _ in range(epochs) for sweeper in fleet
               for i in sweeper.ordered_indices()]
    assert len(visited) == total
    assert len(set(visited)) == total, (
        f"{n_ranks} ranks x {worlds} worlds x {epochs} epochs claims {total} "
        f"episodes but drew only {len(set(visited))} distinct initial states"
    )


def test_a_fleet_larger_than_the_bank_wraps_visibly_rather_than_failing():
    """Reuse past the bank is acceptable; silently claiming independence is not."""
    fleet = _fleet(n_ranks=2, worlds_per_rank=2, bank=6)
    visited = [i for _ in range(3) for sweeper in fleet
               for i in sweeper.ordered_indices()]
    assert len(visited) == 12
    assert set(visited) <= set(range(6))
    assert len(set(visited)) == 6, "a 6-state bank cannot yield more than 6 states"


# ---------------------------------------------------------------------------
# "Sweep the bank" and "replay the identical state" are different needs.
#
# Measured 2026-08-28 in two independent fresh GPU processes (stock NEWTON,
# and NEWTON+v5 pivot-floor -- the two arms agreed to the pre-existing
# GPU-reduction noise floor documented in `warp_vec_env.py`, ~1e-7, so this is
# not a NEWTON-path or pivot-floor defect): two back-to-back
# `reset(randomize=False)` calls on ONE `WarpVecEnv` resolve to `[0, 1]` then
# `[2, 3]` -- the cursor doing exactly what it is designed to do.
# `test_deterministic_reset_is_actually_deterministic` and
# `test_actions_reach_the_right_task_block` (both in
# `test_mjwarp_libero_env.py`) called `reset(randomize=False)` repeatedly
# expecting the SAME state back each time; the sweep cursor was never the
# right primitive for that request, and nothing was broken by the ordered
# sweep itself -- both tests reproduced their exact reported failure numbers
# (qpos delta 0.04516888; fan-out separation 0.09460966 / 0.055138588 =
# 1.7159x) from pure index arithmetic before any physics ran. `advance=False`
# below is the primitive those two tests were missing.
# ---------------------------------------------------------------------------


def test_advance_false_replays_the_current_state_without_moving_the_cursor():
    """The primitive `test_deterministic_reset_is_actually_deterministic` and
    `test_actions_reach_the_right_task_block` needed and did not have.

    Calling the ordered branch with `advance=False` must hand back the SAME
    indices every time, and the cursor must not move -- otherwise a caller
    that wants "replay this exact state" (a unit-test determinism check, or a
    routing probe that needs an unchanging baseline across several calls)
    keeps getting silently reassigned to the next sweep position instead.
    """
    sweeper = _Sweeper(n_worlds=2, bank=50)
    first = sweeper.ordered_indices(advance=False)
    second = sweeper.ordered_indices(advance=False)
    third = sweeper.ordered_indices(advance=False)
    assert first == second == third == [0, 1]
    assert sweeper._reset_cursor == 0, (
        "advance=False must not move the cursor -- a later advance=True call "
        "has to resume exactly where the sweep left off"
    )


def test_advance_false_does_not_disturb_a_later_advancing_sweep():
    """`advance=False` is a peek, not a fork: the sweep must resume from
    wherever it was before the peek(s), as if they had never happened."""
    sweeper = _Sweeper(n_worlds=2, bank=50)
    sweeper.ordered_indices()                     # cursor 0 -> 2
    for _ in range(5):                             # repeated peeks
        assert sweeper.ordered_indices(advance=False) == [2, 3]
    assert sweeper.ordered_indices() == [2, 3]     # resumes, then advances
    assert sweeper.ordered_indices() == [4, 5]


def test_advance_defaults_true_so_every_existing_caller_is_unaffected():
    """The default must reproduce the pre-existing sweep behaviour exactly --
    this fix must not change what a production evaluation sees."""
    sweeper = _Sweeper(n_worlds=2, bank=50)
    visited = [i for _ in range(5) for i in sweeper.ordered_indices()]
    assert visited == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_the_real_env_reset_supports_a_non_advancing_replay():
    """Guard against `advance` being dropped from `WarpVecEnv.reset` itself,
    or wired in but never actually gating the cursor increment."""
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    src = open(_find("warp_vec_env.py"), encoding="utf-8").read()
    header = src[src.index("    def reset(self, *, randomize"):]
    header = header[: header.index("\n", header.index("-> dict:"))]
    assert "advance: bool = True" in header, (
        "WarpVecEnv.reset lost its advance parameter, or changed its default "
        "-- every existing sweep caller relies on advance defaulting True"
    )
    body = src[src.index("    def reset(self, *, randomize"):]
    body = body[: body.index("\n    def ", 1)]
    assert "if advance:" in body and "_reset_cursor += self._sweep_stride" in body, (
        "the ordered branch no longer gates the cursor increment on `advance` "
        "-- advance=False would then still silently move the sweep forward"
    )


# ---------------------------------------------------------------------------
# `advance=False` is only order-independent if nothing upstream has already
# moved the cursor.  Measured 2026-08-28: in `test_mjwarp_libero_env.py`'s
# module-scoped `env` fixture, an earlier unrelated test's
# `reset(randomize=False)` moved the cursor from `[0,1]` to `[2,3]` before a
# later test's `advance=False` calls ran -- and state `[2,3]`'s GPU-reduction
# settle noise for that task happened to be ~10x larger than state `[0,1]`'s,
# turning a comfortably-passing assertion into a marginal failure purely from
# test execution order.  `state_ids` is the primitive that does not have this
# problem: it never reads the cursor, so it cannot inherit contamination from
# whatever ran before it.
# ---------------------------------------------------------------------------


def test_explicit_state_ids_ignore_the_cursor_entirely():
    """`state_ids` must give the same answer no matter where the cursor is."""
    sweeper = _Sweeper(n_worlds=2, bank=50)
    sweeper.ordered_indices()               # cursor 0 -> 2
    sweeper.ordered_indices()               # cursor 2 -> 4
    sweeper.ordered_indices()               # cursor 4 -> 6
    assert sweeper.explicit_indices([0, 1]) == [0, 1]
    assert sweeper._reset_cursor == 6, (
        "explicit_indices must not read or move the cursor -- a caller that "
        "wants a specific state regardless of prior calls needs this to be "
        "completely independent of sweep state"
    )
    # And it stays independent from further sweep calls, in both directions.
    assert sweeper.explicit_indices([0, 1]) == [0, 1]
    assert sweeper.ordered_indices() == [6, 7]


def test_explicit_state_ids_wrap_like_the_ordered_sweep():
    sweeper = _Sweeper(n_worlds=2, bank=6)
    assert sweeper.explicit_indices([5, 6]) == [5, 0]


def test_the_real_env_reset_supports_explicit_state_ids():
    """Guard against `state_ids` being dropped, or accepted but routed
    through the cursor arithmetic instead of indexing the bank directly."""
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    src = open(_find("warp_vec_env.py"), encoding="utf-8").read()
    header = src[src.index("    def reset(self, *, randomize"):]
    header = header[: header.index("\n", header.index("-> dict:"))]
    assert "state_ids=None" in header, (
        "WarpVecEnv.reset lost its state_ids parameter, or changed its "
        "default -- every existing caller relies on state_ids defaulting to "
        "None (fall through to the randomize/ordered-sweep branches)"
    )
    body = src[src.index("    def reset(self, *, randomize"):]
    body = body[: body.index("\n    def ", 1)]
    assert "if state_ids is not None:" in body, (
        "the reset body no longer branches on state_ids before the "
        "randomize/ordered-sweep logic"
    )
    state_ids_branch = body[body.index("if state_ids is not None:"):]
    state_ids_branch = state_ids_branch[: state_ids_branch.index("elif randomize:")]
    assert "_reset_cursor" not in state_ids_branch, (
        "the state_ids branch reads or writes _reset_cursor -- it must be "
        "completely independent of the sweep cursor to be order-independent"
    )


def test_the_real_env_threads_a_cross_rank_offset_into_the_sweep():
    """Guard the wiring, not just the arithmetic.

    The arithmetic above can be perfect while `MJWarpLiberoEnv` never passes
    the rank down -- which is exactly the state the code was in.
    """
    import os

    here = os.path.dirname(os.path.abspath(__file__))

    vec = open(_find("warp_vec_env.py"), encoding="utf-8").read()
    assert "sweep_offset" in vec and "sweep_stride" in vec, (
        "WarpVecEnv takes no cross-rank sweep parameters"
    )
    body = vec[vec.index("    def reset(self, *, randomize"):]
    body = body[: body.index("\n    def ", 1)]
    assert "_sweep_offset" in body and "_sweep_stride" in body, (
        "the ordered branch of WarpVecEnv.reset ignores the cross-rank offset"
    )

    env = open(_find("mjwarp_libero_env.py"), encoding="utf-8").read()
    assert "sweep_offset=" in env, (
        "MJWarpLiberoEnv never passes a sweep offset down to WarpVecEnv, so "
        "every rank starts its cursor at zero and they all walk the same states"
    )
    assert "total_num_processes" in env, (
        "the stride needs the worker count; RLinf supplies it as "
        "total_num_processes"
    )
