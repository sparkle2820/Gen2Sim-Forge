from __future__ import annotations

from dataclasses import dataclass

from rlinf_global_training import RLinfGlobalTraining, TrainingSpec
from rlinf_libero_adapter import LiberoMJWarpAdapter


@dataclass
class _Task:
    problem_folder: str
    bddl_file: str
    language: str


class _Benchmark:
    def __init__(self):
        self.tasks = [
            _Task("kitchen", "task_b.bddl", "beta"),
            _Task("kitchen", "task_a.bddl", "alpha"),
        ]

    def get_num_tasks(self):
        return len(self.tasks)

    def get_task(self, index):
        return self.tasks[index]


def test_public_plan_uses_stable_task_keys_and_adapter_owns_indices():
    adapter = LiberoMJWarpAdapter("libero_fake", benchmark_factory=_Benchmark)
    plan = RLinfGlobalTraining({"libero_fake": adapter}).prepare(
        TrainingSpec(benchmarks=("libero_fake",), total_envs=4)
    )
    assert [task.descriptor.task_key for task in plan.tasks] == [
        "kitchen/task_a.bddl", "kitchen/task_b.bddl"
    ]
    assert [task.runtime["task_locator"]["value"] for task in plan.tasks] == [1, 0]
    assert [task.slot for task in plan.tasks] == [0, 1]


def test_adapter_discovery_is_stable_across_instances():
    a = LiberoMJWarpAdapter("libero_fake", benchmark_factory=_Benchmark)
    b = LiberoMJWarpAdapter("libero_fake", benchmark_factory=_Benchmark)
    pa = RLinfGlobalTraining({"libero_fake": a}).prepare(
        TrainingSpec(benchmarks=("libero_fake",), total_envs=4)
    )
    pb = RLinfGlobalTraining({"libero_fake": b}).prepare(
        TrainingSpec(benchmarks=("libero_fake",), total_envs=4)
    )
    assert pa.registry_sha256 == pb.registry_sha256
    assert pa.plan_sha256 == pb.plan_sha256
