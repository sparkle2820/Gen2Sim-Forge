from __future__ import annotations

import pytest

from summarize_solver_fidelity import compare_logs, parse_log


def _log(solver: str, *, success: int = 3, effective: int = 1) -> str:
    return "\n".join(
        (
            f"### FIDELITY_START solver={solver} suite=x tasks=1 demos=0 worlds=4 time=x",
            f"### TASK_START task=0 solver={solver} time=x",
            "controller=x physics_solver="
            f"{solver} solver_original=2 solver_effective={effective} other=x",
            f"CPU LIBERO _check_success: {success}/5",
            f"CPU LIBERO _check_success worlds: {success * 4}/20",
            f"### TASK_DONE task=0 solver={solver} time=x",
            f"### FIDELITY_DONE solver={solver} suite=x time=x",
        )
    )


def test_complete_paired_logs_are_summarized():
    result = compare_logs(_log("newton", success=3, effective=2), _log("cg", success=4))
    assert result["aggregate"] == {
        "newton_worlds_success": 12,
        "cg_worlds_success": 16,
        "worlds_total": 20,
    }
    assert result["tasks"][0]["world_success_delta"] == 4


def test_paired_labels_must_reach_different_effective_solvers():
    with pytest.raises(ValueError, match="same solver"):
        compare_logs(
            _log("newton", effective=2),
            _log("cg", effective=2),
        )


@pytest.mark.parametrize(
    "bad",
    (
        "### FIDELITY_DONE solver=cg suite=x time=x",
        _log("cg").replace("CPU LIBERO _check_success worlds: 12/20\n", ""),
        _log("cg") + "\nTraceback (most recent call last)",
        _log("cg").replace("tasks=1", "tasks=2"),
    ),
)
def test_absence_crash_and_coverage_gaps_never_count_as_pass(bad):
    with pytest.raises(ValueError):
        parse_log(bad)
