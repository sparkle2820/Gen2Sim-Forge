#!/usr/bin/env python3
"""The judged criteria: the small functions that decide what a run REPORTS.

`flow_mjwarp_frozen_eval.py` and `flow_mjwarp_ppo.py` carry ~49 decision points
each and have no tests. That is not an oversight; it is a consequence of shape.
Both are argparse mains with the logic inline, so the only entry point is a
command line and the only verification is a run -- which takes hours. It
explains why this repo's defects share a profile: **found only after a full
run, if at all.**

## Why only the criteria are lifted, not the loops

Extracting pure functions for testability is the obvious move and it has already
failed here more than once: `OscManager::resetEpochs()` had a green unit test the
whole time its call site was missing; the curb factor's normal vector was
self-consistently inverted and passed its numerical-Jacobian test; a guard test
of mine asserted a NAME the mutation happily kept supplying. Pulling steps out
relocates the bug into the call relationship, where nothing looks at it.

So what moves here is only what **decides**: thresholds, verdicts, reported
statistics. The loops stay in `main()` where they can be read next to the state
they mutate.

## The defect this extraction found

`wilson_interval` existed twice, and the two disagreed on exactly one input:

    trials == 0    frozen_eval -> [0.0, 1.0]      attribution_stats -> (0.0, 0.0)

Everywhere else they agree to 1e-12. `(0.0, 0.0)` is a zero-width confidence
interval derived from zero data -- it reads, in a results table, as "measured
zero, with certainty".

⚠️ And the version carrying it was **the tested one**:
`test_attribution_stats.py` asserted `wilson_interval(0, 0) == (0.0, 0.0)`.
The case was not missed; the wrong answer was pinned. A test that locks in a
wrong value is worse than no test, because the value then looks verified.
"""
from __future__ import annotations

import math

Z95 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z95) -> tuple:
    """Wilson score interval. Correct at small N, where the normal approximation
    is not -- which is the regime this project reports in (50 trials, 384 worlds).

    `trials == 0` returns the FULL range. No data constrains nothing, and a
    degenerate interval is the one output here that can be wrong while looking
    authoritative.
    """
    if trials < 0 or successes < 0:
        raise ValueError(f"negative counts: {successes}/{trials}")
    if successes > trials:
        raise ValueError(
            f"{successes} successes out of {trials} trials -- a counter is being "
            f"accumulated across a boundary it should have been reset at")
    if trials == 0:
        return (0.0, 1.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = (z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
              / denominator)
    return (max(0.0, center - margin), min(1.0, center + margin))


def settled_success_is_not_a_policy_success(success_step: int) -> bool:
    """A success recorded at step 0 happened before the policy acted.

    `flow_mjwarp_frozen_eval` checks success right after settling and latches it
    with `success_steps = 0`. If a task's initial state already satisfies its
    goal predicate, that counts toward the reported rate with the policy having
    done nothing.

    ⚫ Whether this occurs in LIBERO is NOT established -- initial states are
    supposed to violate the goal. This exists so the case can be counted rather
    than assumed away; report these separately instead of letting them sit
    inside the success rate.
    """
    return success_step == 0


def success_check_is_exact(check_every: int) -> bool:
    """`--success_check_every N > 1` samples the goal predicate.

    The flag's own help text says values above 1 "may miss transient success".
    A missed transient success is an UNDER-count, so a rate produced this way is
    a lower bound, not a measurement -- and nothing currently records which of
    the two a given number is.
    """
    if check_every < 1:
        raise ValueError(f"check_every must be >= 1, got {check_every}")
    return check_every == 1


# `paired_direction_agreement` lived here and was deleted 2026-08-16: zero
# callers, and the one place doing a paired comparison (`attribution_stats`)
# uses McNemar on discordant pairs, which is the right statistic for BINARY
# outcomes -- sign agreement over continuous deltas is a different tool with no
# site here. Extracting a criterion nothing calls is the same "declared but
# never reached" pattern this module's docstring complains about.
