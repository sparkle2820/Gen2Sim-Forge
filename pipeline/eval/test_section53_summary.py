#!/usr/bin/env python3
"""CPU-only tests for the section-53 supervisor summaries."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

from summarize_section53_runs import (
    analyze_n1c,
    n1b_decision,
    noise_is_deterministic,
    validate_eval_result,
)


SHA = "a" * 64


def _noise(discordant: int) -> dict:
    return {
        "num_repeats": 5,
        "n_trials": 50,
        "success_span": 0 if discordant == 0 else 4,
        "unstable_episodes": 0 if discordant == 0 else 8,
        "mean_discordant": float(discordant),
        "pairwise_discordant": [discordant] * 10,
    }


def _probe(*, physics: float, image: float, repeat_render: float) -> dict:
    return {
        "source_checkpoint_sha256": SHA,
        "cuda_graph_requested": False,
        "first_divergence": None,
        "stages": [{"name": "reset", "qpos": {"max_abs": physics}}],
        "policy_observation": {
            "main_image": {"max_abs": image},
            "wrist_image": {"max_abs": 0.0},
        },
        "repeat_render_same_state": {
            "main_image": {"max_abs": repeat_render},
            "wrist_image": {"max_abs": 0.0},
        },
    }


def test_noise_classification():
    deterministic = _noise(0)
    noisy = _noise(7)
    assert noise_is_deterministic(deterministic)
    assert not noise_is_deterministic(noisy)
    renderer = n1b_decision(deterministic, deterministic, noisy)
    assert renderer["localized_direction"] == "mjwarp_renderer"
    physics = n1b_decision(deterministic, noisy, noisy)
    assert physics["localized_direction"] == "mjwarp_physics"
    contradiction = n1b_decision(noisy, noisy, noisy)
    assert contradiction["localized_direction"] == "runner_or_policy_contradiction"


def test_n1c_renderer_and_physics_evidence():
    renderer_n1b = n1b_decision(_noise(0), _noise(0), _noise(7))
    renderer = analyze_n1c(
        renderer_n1b,
        {
            "raw_zero": _probe(physics=0.0, image=0.0, repeat_render=0.0),
            "osc_shared_by_init": _probe(physics=0.0, image=1 / 255, repeat_render=1 / 255),
        },
        SHA,
    )
    assert renderer["mechanism"] == "mjwarp_renderer_same_state_nondeterminism"
    assert renderer["n1d_eligible"] and renderer["recommended_repetitions_k"] == 5

    physics_n1b = n1b_decision(_noise(0), _noise(5), _noise(7))
    physics = analyze_n1c(
        physics_n1b,
        {
            "raw_zero": _probe(physics=1e-7, image=0.0, repeat_render=0.0),
            "osc_shared_by_init": _probe(physics=0.0, image=0.0, repeat_render=0.0),
        },
        SHA,
    )
    assert physics["mechanism"] == "mjwarp_physics_state_divergence"
    assert physics["mechanism_conclusive"]


def test_validate_official_contract():
    payload = {
        "source_checkpoint_sha256": SHA,
        "suite": "libero_spatial",
        "task_id": 3,
        "init_state_indices": list(range(50)),
        "episode_success": [True] * 42 + [False] * 8,
        "official_successes": 42,
        "official_trials": 50,
        "official_loop_contract": {
            "physics_backend": "cpu",
            "controller": "robosuite_osc_pose",
            "observation_backend": "cpu_mujoco",
            "observation_phase": "stale",
        },
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        report = validate_eval_result(
            path,
            checkpoint_sha256=SHA,
            suite="libero_spatial",
            task_id=3,
            trials=50,
            kind="official",
        )
    assert report["valid"] and report["successes"] == 42


def main() -> int:
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"  PASS  {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
