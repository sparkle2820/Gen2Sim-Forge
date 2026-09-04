"""Pure promotion decisions for paired LIBERO-10 frozen evaluations."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite
from typing import Literal


@dataclass(frozen=True)
class PromotionEvidence:
    """Evidence collected from paired baseline and candidate evaluations."""

    baseline_successes: int
    candidate_successes: int
    baseline_task_successes: tuple[int, ...]
    candidate_task_successes: tuple[int, ...]
    baseline_episodes: int
    candidate_episodes: int
    candidate_only: int
    baseline_only: int
    error_count: int
    incomplete_count: int
    nan_count: int
    gae_failure_count: int


@dataclass(frozen=True)
class PromotionThresholds:
    """Promotion thresholds; defaults encode the global-training policy."""

    required_episodes: int = 200
    expected_tasks: int = 10
    episodes_per_task: int = 20
    mcnemar_alpha: float = 0.05
    min_overall_gain_pp: float = 5.0
    min_nonregressed_tasks: int = 6
    max_task_regression_pp: float = 15.0


@dataclass(frozen=True)
class PromotionMetrics:
    """Derived metrics used by the decision."""

    overall_gain_pp: float | None
    mcnemar_exact_p: float | None
    nonregressed_tasks: int | None
    worst_task_regression_pp: float | None


@dataclass(frozen=True)
class PromotionReason:
    """Machine-readable explanation for one failed promotion gate."""

    code: str
    observed: object
    required: object
    detail: str


@dataclass(frozen=True)
class PromotionDecision:
    """Final promotion verdict and all failed gates."""

    promote: bool
    verdict: Literal["promote", "reject"]
    reasons: tuple[PromotionReason, ...]
    metrics: PromotionMetrics


_EMPTY_METRICS = PromotionMetrics(
    overall_gain_pp=None,
    mcnemar_exact_p=None,
    nonregressed_tasks=None,
    worst_task_regression_pp=None,
)


def _is_nonnegative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _validation_issues(
    evidence: PromotionEvidence, thresholds: PromotionThresholds
) -> tuple[str, ...]:
    issues: list[str] = []
    count_fields = (
        "baseline_successes",
        "candidate_successes",
        "baseline_episodes",
        "candidate_episodes",
        "candidate_only",
        "baseline_only",
        "error_count",
        "incomplete_count",
        "nan_count",
        "gae_failure_count",
    )
    for field_name in count_fields:
        if not _is_nonnegative_int(getattr(evidence, field_name)):
            issues.append(f"{field_name} must be a non-negative integer")

    integer_thresholds = (
        "required_episodes",
        "expected_tasks",
        "episodes_per_task",
    )
    for field_name in integer_thresholds:
        value = getattr(thresholds, field_name)
        if type(value) is not int or value <= 0:
            issues.append(f"{field_name} must be a positive integer")
    if not _is_nonnegative_int(thresholds.min_nonregressed_tasks):
        issues.append("min_nonregressed_tasks must be a non-negative integer")

    numeric_thresholds = (
        "mcnemar_alpha",
        "min_overall_gain_pp",
        "max_task_regression_pp",
    )
    for field_name in numeric_thresholds:
        value = getattr(thresholds, field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
        ):
            issues.append(f"{field_name} must be a finite number")

    if issues:
        return tuple(issues)
    if not 0.0 < thresholds.mcnemar_alpha < 1.0:
        issues.append("mcnemar_alpha must be between zero and one")
    if not 0.0 <= thresholds.min_overall_gain_pp <= 100.0:
        issues.append("min_overall_gain_pp must be between zero and 100")
    if not 0.0 <= thresholds.max_task_regression_pp <= 100.0:
        issues.append("max_task_regression_pp must be between zero and 100")
    if thresholds.min_nonregressed_tasks > thresholds.expected_tasks:
        issues.append("min_nonregressed_tasks cannot exceed expected_tasks")

    task_fields = ("baseline_task_successes", "candidate_task_successes")
    valid_task_fields: dict[str, bool] = {}
    for field_name in task_fields:
        values = getattr(evidence, field_name)
        try:
            task_count = len(values)
        except TypeError:
            issues.append(f"{field_name} must be a finite sequence")
            valid_task_fields[field_name] = False
            continue
        if task_count != thresholds.expected_tasks:
            issues.append(
                f"{field_name} must contain {thresholds.expected_tasks} tasks"
            )
        valid_entries = all(
            _is_nonnegative_int(value)
            and value <= thresholds.episodes_per_task
            for value in values
        )
        if not valid_entries:
            issues.append(
                f"{field_name} entries must be integer successes in "
                f"[0, {thresholds.episodes_per_task}]"
            )
        valid_task_fields[field_name] = (
            task_count == thresholds.expected_tasks and valid_entries
        )

    if valid_task_fields.get("baseline_task_successes") and (
        sum(evidence.baseline_task_successes) != evidence.baseline_successes
    ):
        issues.append("baseline per-task successes do not sum to baseline total")
    if valid_task_fields.get("candidate_task_successes") and (
        sum(evidence.candidate_task_successes) != evidence.candidate_successes
    ):
        issues.append("candidate per-task successes do not sum to candidate total")
    if evidence.baseline_successes > evidence.baseline_episodes:
        issues.append("baseline successes exceed baseline episodes")
    if evidence.candidate_successes > evidence.candidate_episodes:
        issues.append("candidate successes exceed candidate episodes")
    if (
        evidence.candidate_successes - evidence.baseline_successes
        != evidence.candidate_only - evidence.baseline_only
    ):
        issues.append("paired discordants disagree with the aggregate success delta")

    shared_successes = evidence.baseline_successes - evidence.baseline_only
    if shared_successes < 0:
        issues.append("baseline_only exceeds baseline successes")
    paired_union = (
        shared_successes + evidence.candidate_only + evidence.baseline_only
    )
    if paired_union > min(evidence.baseline_episodes, evidence.candidate_episodes):
        issues.append("paired outcome counts exceed the available episode pairs")
    return tuple(issues)


def _invalid_decision(issues: tuple[str, ...]) -> PromotionDecision:
    reason = PromotionReason(
        code="INVALID_EVIDENCE",
        observed=issues,
        required="internally consistent non-negative paired evaluation evidence",
        detail="Promotion was refused before computing metrics.",
    )
    return PromotionDecision(False, "reject", (reason,), _EMPTY_METRICS)


def _exact_mcnemar_p(candidate_only: int, baseline_only: int) -> float:
    discordant = candidate_only + baseline_only
    if discordant == 0:
        return 1.0
    lower_tail = sum(
        comb(discordant, successes)
        for successes in range(min(candidate_only, baseline_only) + 1)
    )
    return min(1.0, 2.0 * lower_tail / (2**discordant))


def decide_promotion(
    evidence: PromotionEvidence,
    thresholds: PromotionThresholds = PromotionThresholds(),
) -> PromotionDecision:
    """Return a deterministic promotion decision from frozen-eval evidence."""

    issues = _validation_issues(evidence, thresholds)
    if issues:
        return _invalid_decision(issues)

    baseline_rate = evidence.baseline_successes / evidence.baseline_episodes
    candidate_rate = evidence.candidate_successes / evidence.candidate_episodes
    task_deltas_pp = tuple(
        100.0 * (candidate - baseline) / thresholds.episodes_per_task
        for baseline, candidate in zip(
            evidence.baseline_task_successes,
            evidence.candidate_task_successes,
        )
    )
    metrics = PromotionMetrics(
        overall_gain_pp=100.0 * (candidate_rate - baseline_rate),
        mcnemar_exact_p=_exact_mcnemar_p(
            evidence.candidate_only, evidence.baseline_only
        ),
        nonregressed_tasks=sum(delta >= 0.0 for delta in task_deltas_pp),
        worst_task_regression_pp=max((max(0.0, -delta) for delta in task_deltas_pp)),
    )
    reasons: list[PromotionReason] = []

    def refuse(code: str, observed: object, required: object, detail: str) -> None:
        reasons.append(PromotionReason(code, observed, required, detail))

    if (
        evidence.baseline_episodes != thresholds.required_episodes
        or evidence.candidate_episodes != thresholds.required_episodes
    ):
        refuse(
            "INCOMPLETE_EVALUATION",
            (evidence.baseline_episodes, evidence.candidate_episodes),
            (thresholds.required_episodes, thresholds.required_episodes),
            "Both frozen evaluations must contain the complete episode set.",
        )
    if evidence.error_count != 0:
        refuse(
            "RUN_ERRORS",
            evidence.error_count,
            0,
            "Evaluation errors make the comparison ineligible for promotion.",
        )
    if evidence.incomplete_count != 0:
        refuse(
            "RUN_INCOMPLETE",
            evidence.incomplete_count,
            0,
            "Incomplete evaluation records make the comparison ineligible.",
        )
    if evidence.candidate_only <= evidence.baseline_only:
        refuse(
            "PAIR_DIRECTION",
            (evidence.candidate_only, evidence.baseline_only),
            "candidate_only > baseline_only",
            "Paired outcomes must favor the candidate.",
        )
    if metrics.mcnemar_exact_p >= thresholds.mcnemar_alpha:
        refuse(
            "MCNEMAR_NOT_SIGNIFICANT",
            metrics.mcnemar_exact_p,
            f"p < {thresholds.mcnemar_alpha}",
            "The two-sided exact McNemar test is not significant.",
        )
    if metrics.overall_gain_pp + 1e-12 < thresholds.min_overall_gain_pp:
        refuse(
            "OVERALL_GAIN_TOO_SMALL",
            metrics.overall_gain_pp,
            f">= {thresholds.min_overall_gain_pp} percentage points",
            "The aggregate success-rate improvement is below the promotion floor.",
        )
    if metrics.nonregressed_tasks < thresholds.min_nonregressed_tasks:
        refuse(
            "TASK_NONREGRESSION_TOO_LOW",
            metrics.nonregressed_tasks,
            f">= {thresholds.min_nonregressed_tasks} tasks",
            "Too few LIBERO-10 tasks match or improve on baseline.",
        )
    if metrics.worst_task_regression_pp > (
        thresholds.max_task_regression_pp + 1e-12
    ):
        refuse(
            "TASK_REGRESSION_TOO_LARGE",
            metrics.worst_task_regression_pp,
            f"<= {thresholds.max_task_regression_pp} percentage points",
            "At least one task regresses beyond the allowed limit.",
        )
    if evidence.nan_count != 0:
        refuse(
            "NAN_DETECTED",
            evidence.nan_count,
            0,
            "NaN observations make the candidate unstable.",
        )
    if evidence.gae_failure_count != 0:
        refuse(
            "GAE_FAILURE",
            evidence.gae_failure_count,
            0,
            "Non-finite or failed GAE observations make the candidate unstable.",
        )

    promote = not reasons
    return PromotionDecision(
        promote=promote,
        verdict="promote" if promote else "reject",
        reasons=tuple(reasons),
        metrics=metrics,
    )
