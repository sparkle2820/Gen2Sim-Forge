from __future__ import annotations

import pytest

from global_run_verdict import REQUIRED_MARKERS, classify_run


def _complete_log():
    return "\n".join(marker for marker, _ in REQUIRED_MARKERS)


def test_runtime_error_has_precedence_over_all_missing_tail_markers():
    assert classify_run("Traceback: mass solve failed", rc=255, steps=0, budget=1) == (
        "RUNTIME_ERROR"
    )


def test_short_successful_process_is_not_called_complete():
    assert classify_run(_complete_log(), rc=0, steps=0, budget=1) == "STOPPED_EARLY"


@pytest.mark.parametrize("missing,expected", REQUIRED_MARKERS)
def test_each_required_marker_can_make_the_classifier_red(missing, expected):
    text = _complete_log().replace(missing, "")
    assert classify_run(text, rc=0, steps=1, budget=1) == expected


def test_cpu_fallback_is_refused_even_when_all_positive_markers_exist():
    text = _complete_log() + "\nOffScreenRenderEnv"
    assert classify_run(text, rc=0, steps=1, budget=1) == "CPU_FALLBACK"


def test_complete_requires_runtime_steps_and_every_contract_marker():
    assert classify_run(_complete_log(), rc=0, steps=1, budget=1) == "COMPLETED"
