#!/usr/bin/env python3
"""Task-agnostic potential shaping from benchmark goal predicates.

The tracker consumes only per-predicate truth values and non-negative gaps. It
does not know LIBERO task IDs, object classes, or action recipes. Every
predicate is normalized by its own episode-initial gap, so metres and radians
never share a hand-tuned weight. Benchmark adapters remain responsible for
turning their native predicates into this small interface.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np


_ARTICULATION = frozenset(("open", "close", "turnon", "turnoff"))
_POSITIONAL = frozenset(("on", "in"))


def _same_fixture(left: object, right: object) -> bool:
    a, b = str(left or "").lower(), str(right or "").lower()
    return bool(a and b and (a in b or b in a))


def infer_predicate_dependencies(specs: Sequence[Mapping]) -> dict[int, tuple[int, ...]]:
    """Infer fixture-goal dependencies from predicate argument ownership.

    If an articulation target owns the region used by one or more positional
    goals, its score is gated by those positional scores. This prevents a
    close/turn-on predicate from being banked before placement without encoding
    a task-specific order or task ID.
    """
    positional = [
        (index, spec)
        for index, spec in enumerate(specs)
        if str(spec.get("pred", "")).lower() in _POSITIONAL
    ]
    result = {}
    for index, spec in enumerate(specs):
        if str(spec.get("pred", "")).lower() not in _ARTICULATION:
            continue
        target = spec.get("A")
        deps = tuple(
            pos_index
            for pos_index, pos_spec in positional
            if _same_fixture(target, pos_spec.get("B"))
        )
        if deps:
            result[index] = deps
    return result


class NormalizedPredicateProgress:
    """Potential-difference reward over independently normalized predicates."""

    def __init__(
        self,
        num_predicates: int,
        *,
        dependencies: Optional[Mapping[int, Sequence[int]]] = None,
        gamma: float = 0.99,
        coefficient: float = 1.0,
        gap_floor: float = 1e-4,
        unsatisfied_cap: float = 0.95,
    ) -> None:
        if num_predicates <= 0:
            raise ValueError("num_predicates must be positive")
        if not 0.0 < gamma <= 1.0 or coefficient < 0.0 or gap_floor <= 0.0:
            raise ValueError("invalid gamma/coefficient/gap_floor")
        if not 0.0 < unsatisfied_cap < 1.0:
            raise ValueError("unsatisfied_cap must be in (0, 1)")
        self.num_predicates = int(num_predicates)
        self.gamma = float(gamma)
        self.coefficient = float(coefficient)
        self.gap_floor = float(gap_floor)
        self.unsatisfied_cap = float(unsatisfied_cap)
        self.dependencies = {
            int(owner): tuple(int(dep) for dep in deps)
            for owner, deps in (dependencies or {}).items()
        }
        for owner, deps in self.dependencies.items():
            if not 0 <= owner < self.num_predicates or not deps:
                raise ValueError(f"invalid dependency owner {owner}: {deps}")
            if owner in deps or any(not 0 <= dep < self.num_predicates for dep in deps):
                raise ValueError(f"invalid predicate dependency {owner}: {deps}")
        self.initial_gap: Optional[np.ndarray] = None
        self.previous_potential: Optional[np.ndarray] = None

    def _arrays(self, done, gap) -> tuple[np.ndarray, np.ndarray]:
        done = np.asarray(done, dtype=bool)
        gap = np.asarray(gap, dtype=np.float32)
        if done.ndim != 2 or done.shape != gap.shape:
            raise ValueError(
                f"done/gap must have the same [world,predicate] shape, got "
                f"{done.shape}/{gap.shape}"
            )
        if done.shape[1] != self.num_predicates:
            raise ValueError(
                f"expected {self.num_predicates} predicates, got {done.shape[1]}"
            )
        if not np.isfinite(gap).all():
            raise ValueError("predicate gap contains non-finite values")
        if (gap < 0.0).any():
            raise ValueError("predicate gaps must be non-negative")
        return done, gap

    def _potential(self, done: np.ndarray, gap: np.ndarray) -> np.ndarray:
        if self.initial_gap is None or self.initial_gap.shape != gap.shape:
            raise RuntimeError("predicate progress must be reset before step")
        score = 1.0 - gap / self.initial_gap
        score = np.clip(score, 0.0, self.unsatisfied_cap)
        score = np.where(done, 1.0, score).astype(np.float32)
        # Use a copy of ungated positional scores so dependency order cannot make
        # the result depend on dict insertion order.
        base_score = score.copy()
        for owner, deps in self.dependencies.items():
            gate = base_score[:, deps].mean(axis=1)
            score[:, owner] *= gate
        return score.mean(axis=1).astype(np.float32)

    def reset(self, done, gap, indices: Optional[Sequence[int]] = None) -> None:
        done, gap = self._arrays(done, gap)
        worlds = done.shape[0]
        if self.initial_gap is None or self.initial_gap.shape != gap.shape:
            if indices is not None:
                raise ValueError("partial reset cannot initialize an empty tracker")
            self.initial_gap = np.maximum(gap, self.gap_floor).astype(np.float32)
            self.previous_potential = np.zeros(worlds, dtype=np.float32)
            self.previous_potential[:] = self._potential(done, gap)
            return
        idx = (
            np.arange(worlds, dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64).ravel()
        )
        if idx.size and (idx.min() < 0 or idx.max() >= worlds):
            raise IndexError(f"predicate reset indices out of range: {idx.tolist()}")
        self.initial_gap[idx] = np.maximum(gap[idx], self.gap_floor)
        potential = self._potential(done, gap)
        self.previous_potential[idx] = potential[idx]

    def step(self, done, gap, *, update: bool = True) -> tuple[np.ndarray, np.ndarray]:
        done, gap = self._arrays(done, gap)
        if self.previous_potential is None or self.previous_potential.shape != (done.shape[0],):
            raise RuntimeError("predicate progress must be reset before step")
        potential = self._potential(done, gap)
        reward = self.coefficient * (
            self.gamma * potential - self.previous_potential
        )
        if update:
            self.previous_potential = potential.copy()
        return reward.astype(np.float32), potential

    def state_dict(self) -> dict[str, Optional[np.ndarray]]:
        return {
            "initial_gap": None if self.initial_gap is None else self.initial_gap.copy(),
            "previous_potential": (
                None if self.previous_potential is None
                else self.previous_potential.copy()
            ),
        }
