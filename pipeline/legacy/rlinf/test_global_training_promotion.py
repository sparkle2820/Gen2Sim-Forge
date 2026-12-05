from __future__ import annotations

import pytest

from global_training_promotion import PromotionEvidence, decide_promotion


def passing_evidence(**overrides) -> PromotionEvidence:
    values = {
        "baseline_successes": 100,
        "candidate_successes": 114,
        "baseline_task_successes": (10,) * 10,
        "candidate_task_successes": (12, 11, 11, 12, 11, 11, 12, 11, 11, 12),
        "baseline_episodes": 200,
        "candidate_episodes": 200,
        "candidate_only": 20,
        "baseline_only": 6,
        "error_count": 0,
        "incomplete_count": 0,
        "nan_count": 0,
        "gae_failure_count": 0,
    }
    values.update(overrides)
    return PromotionEvidence(**values)


def test_complete_significant_balanced_candidate_is_promoted():
    decision = decide_promotion(passing_evidence())

    assert decision.promote is True
    assert decision.verdict == "promote"
    assert decision.reasons == ()
    assert decision.metrics.overall_gain_pp == pytest.approx(7.0)
    assert decision.metrics.mcnemar_exact_p == pytest.approx(
        0.009355306625366211
    )
    assert decision.metrics.nonregressed_tasks == 10
    assert decision.metrics.worst_task_regression_pp == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"baseline_episodes": 199}, "INCOMPLETE_EVALUATION"),
        ({"error_count": 1}, "RUN_ERRORS"),
        ({"incomplete_count": 1}, "RUN_INCOMPLETE"),
        (
            {
                "candidate_successes": 100,
                "candidate_task_successes": (10,) * 10,
                "candidate_only": 10,
                "baseline_only": 10,
            },
            "PAIR_DIRECTION",
        ),
        (
            {
                "candidate_successes": 110,
                "candidate_task_successes": (11,) * 10,
                "candidate_only": 20,
                "baseline_only": 10,
            },
            "MCNEMAR_NOT_SIGNIFICANT",
        ),
        (
            {
                "candidate_successes": 109,
                "candidate_task_successes": (11,) * 9 + (10,),
                "candidate_only": 9,
                "baseline_only": 0,
            },
            "OVERALL_GAIN_TOO_SMALL",
        ),
        (
            {
                "candidate_task_successes": (9, 9, 9, 9, 9, 14, 14, 14, 14, 13),
            },
            "TASK_NONREGRESSION_TOO_LOW",
        ),
        (
            {
                "candidate_task_successes": (6,) + (12,) * 9,
            },
            "TASK_REGRESSION_TOO_LARGE",
        ),
        ({"nan_count": 1}, "NAN_DETECTED"),
        ({"gae_failure_count": 1}, "GAE_FAILURE"),
    ],
)
def test_each_failed_gate_rejects_with_a_structured_reason(overrides, expected_code):
    decision = decide_promotion(passing_evidence(**overrides))

    assert decision.promote is False
    assert decision.verdict == "reject"
    reasons = {reason.code: reason for reason in decision.reasons}
    assert expected_code in reasons
    assert reasons[expected_code].observed is not None
    assert reasons[expected_code].required is not None
    assert reasons[expected_code].detail


@pytest.mark.parametrize(
    "evidence",
    [
        passing_evidence(
            candidate_successes=110,
            candidate_task_successes=(11,) * 10,
            candidate_only=13,
            baseline_only=3,
        ),
        passing_evidence(
            candidate_task_successes=(7,) + (12,) * 8 + (11,),
        ),
    ],
    ids=["exactly-five-percentage-points", "exactly-fifteen-point-regression"],
)
def test_inclusive_policy_boundaries_are_accepted(evidence):
    decision = decide_promotion(evidence)

    assert decision.promote is True
    assert decision.reasons == ()


@pytest.mark.parametrize(
    "evidence",
    [
        passing_evidence(baseline_task_successes=(10,) * 9),
        passing_evidence(candidate_task_successes=(12,) * 10),
        passing_evidence(candidate_only=21),
        passing_evidence(nan_count=-1),
        passing_evidence(baseline_episodes=0),
    ],
    ids=[
        "wrong-task-count",
        "task-total-mismatch",
        "paired-total-mismatch",
        "negative-counter",
        "zero-episode-denominator",
    ],
)
def test_malformed_evidence_fails_closed_instead_of_raising(evidence):
    decision = decide_promotion(evidence)

    assert decision.promote is False
    assert decision.verdict == "reject"
    assert tuple(reason.code for reason in decision.reasons) == (
        "INVALID_EVIDENCE",
    )
    assert decision.reasons[0].observed
    assert decision.reasons[0].required
    assert decision.reasons[0].detail
    assert decision.metrics.overall_gain_pp is None
    assert decision.metrics.mcnemar_exact_p is None
