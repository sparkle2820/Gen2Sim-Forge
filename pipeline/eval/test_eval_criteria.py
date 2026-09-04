#!/usr/bin/env python3
"""Tests for the criteria that decide what a run reports.

Mutation-verified. The mutations tried, and which test caught each:

  trials==0 -> (0.0, 0.0)          zero_trials_is_the_full_range
  drop the successes>trials guard  more_successes_than_trials_is_refused
  drop the max(0)/min(1) clamp     interval_stays_inside_zero_one
  settled check returns False      step_zero_success_is_flagged
  check_every guard removed        check_every_below_one_is_refused
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from eval_criteria import (  # noqa: E402
    Z95, settled_success_is_not_a_policy_success, success_check_is_exact,
    wilson_interval,
)


def test_zero_trials_is_the_full_range():
    """The defect this module was extracted to fix.

    Two implementations existed and disagreed on exactly this input: one gave
    [0, 1], the other (0, 0). The second was the TESTED one -- its test asserted
    the zero-width interval, so a value that reads as "measured zero, with
    certainty" looked verified.
    """
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_agrees_with_the_previous_implementations_everywhere_else():
    """Consolidation is only safe if it preserves the numbers already reported.

    These two rates are the ones this project argues about, and the expected
    values are the ones the prior implementations produced.
    """
    lo, hi = wilson_interval(27, 50)
    assert math.isclose(lo, 0.40398871399157477, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(hi, 0.6703034780777566, rel_tol=0, abs_tol=1e-9)
    lo, hi = wilson_interval(43, 50)
    assert math.isclose(lo, 0.7381380628941446, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(hi, 0.9304916657298371, rel_tol=0, abs_tol=1e-9)


def test_interval_stays_inside_zero_one():
    for s, n in ((0, 1), (1, 1), (0, 3), (3, 3), (1, 384), (384, 384)):
        lo, hi = wilson_interval(s, n)
        assert 0.0 <= lo <= hi <= 1.0, f"{s}/{n} -> {(lo, hi)}"


def test_the_clamp_is_load_bearing_not_decoration():
    """Wilson intervals lie in [0, 1] analytically, so a clamp looks redundant --
    and removing it left every other test green.

    It is not redundant. Swept over 79 (successes, trials, z) combinations, two
    escape by floating point; `wilson_interval(0, 10**9)` computes a lower bound
    of about -4.1e-25. The magnitude is irrelevant to any conclusion, but the
    value is written into results JSON, where `-4.1359e-25` reads as a defect.
    """
    lo, hi = wilson_interval(0, 10 ** 9)
    assert lo == 0.0, f"lower bound escaped to {lo!r} -- the clamp was removed"
    assert 0.0 <= hi <= 1.0


def test_more_successes_than_trials_is_refused():
    """`attribution_stats` documents that its `running=` counter is CUMULATIVE
    across tasks and that reading it as per-task inflates the numerator. That
    mistake arrives here as successes > trials, so it is refused rather than
    producing a sqrt of a negative or a rate above one."""
    with pytest.raises(ValueError, match="accumulated across a boundary"):
        wilson_interval(60, 50)


def test_negative_counts_are_refused():
    with pytest.raises(ValueError, match="negative"):
        wilson_interval(-1, 10)


def test_a_wider_z_gives_a_wider_interval():
    """Guards against z being ignored -- a fixed-z implementation would pass
    every other test here."""
    narrow = wilson_interval(25, 50, z=1.0)
    wide = wilson_interval(25, 50, z=Z95)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


# --- the criteria that are about what counts as success --------------------

def test_step_zero_success_is_flagged():
    """A success latched at step 0 happened before the policy acted."""
    assert settled_success_is_not_a_policy_success(0)
    assert not settled_success_is_not_a_policy_success(1)
    assert not settled_success_is_not_a_policy_success(217)


def test_sampled_success_checking_is_not_exact():
    """`--success_check_every N > 1` can miss transient success, so the rate it
    produces is a lower bound. Nothing currently records which kind a number is."""
    assert success_check_is_exact(1)
    assert not success_check_is_exact(2)
    assert not success_check_is_exact(10)


def test_check_every_below_one_is_refused():
    with pytest.raises(ValueError, match="must be >= 1"):
        success_check_is_exact(0)










if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
