from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

from compile_global_run import (  # noqa: E402
    build_libero_env_config,
    load_benchmark_adapters,
)
from rlinf_global_training import (  # noqa: E402
    CompiledTaskRuntime,
    PreparedRun,
    TaskDescriptor,
)


def _plan():
    tasks = tuple(
        CompiledTaskRuntime(
            descriptor=TaskDescriptor("libero_10", f"stable/{key}.bddl", key),
            slot=slot,
            num_envs=2,
            runtime={
                "suite": "libero_10",
                "task_locator": {"kind": "libero_index", "value": locator},
                "language": key,
            },
        )
        for slot, (key, locator) in enumerate((("alpha", 9), ("beta", 2)))
    )
    return PreparedRun(tasks, "r" * 64, "p" * 64, 4)


def _multi_suite_plan():
    rows = (
        ("libero_goal", "goal/alpha.bddl", 7),
        ("libero_spatial", "spatial/beta.bddl", 3),
    )
    tasks = tuple(
        CompiledTaskRuntime(
            descriptor=TaskDescriptor(suite, key, key),
            slot=slot,
            num_envs=2,
            runtime={
                "suite": suite,
                "task_locator": {"kind": "libero_index", "value": locator},
                "language": key,
            },
        )
        for slot, (suite, key, locator) in enumerate(rows)
    )
    return PreparedRun(tasks, "m" * 64, "q" * 64, 4)


def test_generated_env_contains_adapter_locators_and_global_slots():
    env = build_libero_env_config(_plan())
    assert env["task_ids"] == [9, 2]
    assert env["training_task_slots"] == [0, 1]
    assert env["total_num_envs"] == 4
    assert env["reward_mode"] == "predicate_progress"
    assert env["physics_solver"] == "benchmark"
    assert env["newton_pivot_floor"] is True
    # osc_matrix_damping_fix_20260828/FIX_REPORT.md §6: verified fix, must be
    # on for both env.train and env.eval since this one generated block feeds
    # both (config/turbovla_ppo_global.yaml's defaults list composes the same
    # env/libero_global_generated.yaml at @env.train and @env.eval).
    assert env["freeze_worlds_on_success"] is True

    cg_env = build_libero_env_config(_plan(), physics_solver="cg")
    assert cg_env["physics_solver"] == "cg"


def test_generated_env_preserves_suite_task_and_slot_for_multi_suite_plan():
    """A locator is only meaningful inside its suite.

    Flattening the two rows to ``task_ids=[7, 3]`` would silently execute both
    against one suite, so the generated public env contract must keep the
    three fields together.
    """
    env = build_libero_env_config(_multi_suite_plan(), physics_solver="cg")
    assert env["task_specs"] == [
        {"suite": "libero_goal", "task_id": 7, "training_task_slot": 0},
        {"suite": "libero_spatial", "task_id": 3, "training_task_slot": 1},
    ]
    assert env["total_num_envs"] == 4
    assert "task_suite_name" not in env
    assert env["physics_solver"] == "cg"


def test_public_spec_names_benchmarks_but_never_task_ids():
    path = HERE / "config" / "global_training.json"
    text = path.read_text()
    payload = json.loads(text)
    assert payload["task_scope"] == "all_registered"
    assert payload["benchmarks"] == ["libero_10"]
    assert payload["adapter_modules"] == ["rlinf_libero_adapter"]
    assert payload["physics_solver"] == "benchmark"
    assert "task_ids" not in text


def test_all_suite_spec_is_balanced_without_hand_picked_task_ids():
    path = HERE / "config" / "global_training_all_suites.json"
    text = path.read_text()
    payload = json.loads(text)
    assert payload["benchmarks"] == [
        "libero_spatial", "libero_object", "libero_goal", "libero_10"
    ]
    assert payload["task_scope"] == "all_registered"
    # 40 tasks, two ranks: two worlds per task globally and one per rank.
    assert payload["total_envs"] == 80
    assert payload["total_envs"] % (40 * payload["world_size"]) == 0
    assert payload["physics_solver"] == "benchmark"
    assert "task_ids" not in text


def test_all_suite_launcher_stages_training_and_keeps_learning_curve_checkpoints():
    """The first four-suite run is a measured stage, not an uninterruptible 40-step bet."""
    text = (HERE / "run_global_all_suites.sh").read_text()
    assert 'STAGE_STEPS="${RLINF_GLOBAL_STAGE_STEPS:-20}"' in text
    assert 'SAVE_INTERVAL="${RLINF_GLOBAL_SAVE_INTERVAL:-10}"' in text
    assert 'runner.max_steps="$STAGE_STEPS"' in text
    assert 'runner.save_interval="$SAVE_INTERVAL"' in text


def test_adapter_module_seam_adds_a_benchmark_without_core_dispatch(monkeypatch):
    adapter = object()
    module = SimpleNamespace(
        build_adapter=lambda name: adapter if name == "future_benchmark" else None
    )
    monkeypatch.setitem(sys.modules, "test_future_adapter", module)
    got = load_benchmark_adapters(
        ("future_benchmark",), ("test_future_adapter",)
    )
    assert got == {"future_benchmark": adapter}


def test_missing_and_ambiguous_adapter_modules_are_refused(monkeypatch):
    none = SimpleNamespace(build_adapter=lambda _name: None)
    yes_a = SimpleNamespace(build_adapter=lambda _name: object())
    yes_b = SimpleNamespace(build_adapter=lambda _name: object())
    monkeypatch.setitem(sys.modules, "test_none_adapter", none)
    monkeypatch.setitem(sys.modules, "test_yes_adapter_a", yes_a)
    monkeypatch.setitem(sys.modules, "test_yes_adapter_b", yes_b)

    import pytest

    with pytest.raises(ValueError, match="exactly one"):
        load_benchmark_adapters(("future",), ("test_none_adapter",))
    with pytest.raises(ValueError, match="exactly one"):
        load_benchmark_adapters(
            ("future",), ("test_yes_adapter_a", "test_yes_adapter_b")
        )


def test_adapter_module_without_factory_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "test_broken_adapter", SimpleNamespace())
    import pytest

    with pytest.raises(ValueError, match="build_adapter"):
        load_benchmark_adapters(("future",), ("test_broken_adapter",))
