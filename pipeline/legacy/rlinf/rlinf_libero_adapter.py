#!/usr/bin/env python3
"""LIBERO benchmark adapter for registry-wide MJWarp training.

Only this module knows LIBERO's integer task locator. Public training specs use
the suite name and stable BDDL-backed task keys; generated runtime plans carry
the locator after registry hashing and balance checks.
"""
from __future__ import annotations

from typing import Callable, Optional

from rlinf_global_training import BenchmarkAdapter, TaskDescriptor


class LiberoMJWarpAdapter(BenchmarkAdapter):
    def __init__(
        self,
        suite: str,
        *,
        benchmark_factory: Optional[Callable[[], object]] = None,
    ) -> None:
        self.suite = str(suite)
        self.adapter_id = f"libero-mjwarp-v1:{self.suite}"
        self._benchmark_factory = benchmark_factory
        self._locator_by_key: dict[str, int] = {}
        self._language_by_key: dict[str, str] = {}

    def _benchmark(self):
        if self._benchmark_factory is not None:
            return self._benchmark_factory()
        from libero.libero import benchmark

        return benchmark.get_benchmark_dict()[self.suite]()

    def discover_tasks(self):
        bench = self._benchmark()
        count = int(bench.get_num_tasks())
        self._locator_by_key.clear()
        self._language_by_key.clear()
        tasks = []
        for locator in range(count):
            task = bench.get_task(locator)
            key = f"{task.problem_folder}/{task.bddl_file}"
            if key in self._locator_by_key:
                raise ValueError(f"duplicate LIBERO task key {key!r}")
            language = str(task.language)
            self._locator_by_key[key] = locator
            self._language_by_key[key] = language
            tasks.append(TaskDescriptor(self.suite, key, language))
        return tasks

    def compile_task(self, task: TaskDescriptor):
        if task.benchmark != self.suite:
            raise ValueError(
                f"task {task.canonical_id!r} does not belong to {self.suite!r}"
            )
        if task.task_key not in self._locator_by_key:
            # Keep direct use safe; RLinfGlobalTraining calls discover first.
            self.discover_tasks()
        locator = self._locator_by_key.get(task.task_key)
        if locator is None:
            raise KeyError(f"unknown LIBERO task key {task.task_key!r}")
        return {
            "suite": self.suite,
            "task_locator": {"kind": "libero_index", "value": int(locator)},
            "language": self._language_by_key[task.task_key],
            "backend": "mujoco_warp",
        }


def build_adapter(benchmark_name: str):
    """Factory hook consumed by the global compiler's adapter-module seam."""
    name = str(benchmark_name)
    if not name.startswith("libero_"):
        return None
    return LiberoMJWarpAdapter(name)
