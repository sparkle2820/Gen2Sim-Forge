#!/usr/bin/env python3
"""Global, benchmark-neutral contracts for RLinf embodiment training.

This module deliberately has no dependency on RLinf, LIBERO, MuJoCo, or Warp.
Benchmark adapters compile simulator-specific task locators into an immutable
plan; the numerical core consumes only stable task slots and validity masks.
Task locators never enter policy observations.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import torch


class TrainingContractError(ValueError):
    """Fail-closed contract error with a stable machine-readable code."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        self.detail = str(message)
        super().__init__(f"{self.code}: {self.detail}")

    def __reduce__(self):
        # Ray/cloudpickle reconstructs exceptions from their constructor args.
        # ValueError stores only the rendered one-argument string, while this
        # class requires (code, detail); without an explicit reducer the useful
        # contract error is replaced by "Failed to deserialize exception".
        return type(self), (self.code, self.detail)


@dataclass(frozen=True, order=True)
class TaskDescriptor:
    benchmark: str
    task_key: str
    language: str

    @property
    def canonical_id(self) -> str:
        return f"{self.benchmark}/{self.task_key}"


class BenchmarkAdapter(ABC):
    """The only seam allowed to know benchmark-specific task locators."""

    adapter_id: str

    @abstractmethod
    def discover_tasks(self) -> Sequence[TaskDescriptor]:
        """Return every task currently registered by this benchmark."""

    @abstractmethod
    def compile_task(self, task: TaskDescriptor) -> Mapping[str, Any]:
        """Compile one descriptor into JSON-serialisable runtime metadata."""


@dataclass(frozen=True)
class CheckpointContract:
    scope: str = "all_registered"
    task_keys: tuple[str, ...] = ()
    unknown_task_behavior: str = "reject"


@dataclass(frozen=True)
class TrainingSpec:
    benchmarks: tuple[str, ...]
    total_envs: int
    task_scope: str = "all_registered"
    group_size: int = 1
    world_size: int = 1
    physics_solver: str = "benchmark"
    checkpoint: CheckpointContract | None = None


@dataclass(frozen=True)
class CompiledTaskRuntime:
    descriptor: TaskDescriptor
    slot: int
    num_envs: int
    runtime: Mapping[str, Any]


@dataclass(frozen=True)
class PreparedRun:
    tasks: tuple[CompiledTaskRuntime, ...]
    registry_sha256: str
    plan_sha256: str
    total_envs: int


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    except (TypeError, ValueError) as exc:
        raise TrainingContractError(
            "E_NON_SERIALISABLE_PLAN", f"runtime metadata is not JSON-safe: {exc}"
        ) from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


class RLinfGlobalTraining:
    """Compile and run a registry-wide training plan.

    ``prepare`` is intentionally the deep operation. It resolves all tasks,
    checks balance and checkpoint scope, freezes runtime metadata, and hashes
    the result. ``run`` stays thin so launchers cannot silently re-resolve a
    different registry after a plan has been reviewed.
    """

    def __init__(self, adapters: Mapping[str, BenchmarkAdapter]):
        self._adapters = dict(adapters)

    def prepare(self, spec: TrainingSpec) -> PreparedRun:
        if spec.task_scope != "all_registered":
            raise TrainingContractError(
                "E_TASK_SCOPE",
                "global training requires task_scope='all_registered'; use a "
                "diagnostic evaluator for selected tasks",
            )
        if not spec.benchmarks or len(set(spec.benchmarks)) != len(spec.benchmarks):
            raise TrainingContractError(
                "E_BENCHMARK_SET", "benchmarks must be non-empty and unique"
            )
        if spec.total_envs <= 0 or spec.group_size <= 0 or spec.world_size <= 0:
            raise TrainingContractError(
                "E_ENV_COUNT", "total_envs, group_size, and world_size must be positive"
            )
        if spec.physics_solver not in {"benchmark", "cg", "newton"}:
            raise TrainingContractError(
                "E_PHYSICS_SOLVER",
                "physics_solver must be one global policy: benchmark, cg, or newton",
            )
        if spec.checkpoint is not None and spec.checkpoint.scope != "all_registered":
            raise TrainingContractError(
                "E_CHECKPOINT_SCOPE",
                "a selected-task checkpoint cannot seed a registry-wide run; "
                "convert it to a globally scoped checkpoint after cross-task eval",
            )

        discovered: list[tuple[BenchmarkAdapter, TaskDescriptor]] = []
        for benchmark in spec.benchmarks:
            adapter = self._adapters.get(benchmark)
            if adapter is None:
                raise TrainingContractError(
                    "E_ADAPTER_MISSING", f"no adapter registered for {benchmark!r}"
                )
            adapter_id = getattr(adapter, "adapter_id", "")
            if not adapter_id:
                raise TrainingContractError(
                    "E_ADAPTER_ID", f"adapter {benchmark!r} has no stable adapter_id"
                )
            for task in adapter.discover_tasks():
                if task.benchmark != benchmark:
                    raise TrainingContractError(
                        "E_TASK_OWNER",
                        f"{task.canonical_id} was returned by adapter {benchmark!r}",
                    )
                discovered.append((adapter, task))

        discovered.sort(key=lambda pair: pair[1].canonical_id)
        ids = [task.canonical_id for _, task in discovered]
        if not ids or len(ids) != len(set(ids)):
            raise TrainingContractError(
                "E_TASK_REGISTRY", "registry must contain unique tasks"
            )
        if spec.total_envs % len(discovered):
            raise TrainingContractError(
                "E_TASK_BALANCE",
                f"total_envs={spec.total_envs} is not divisible by {len(discovered)} tasks",
            )
        per_task = spec.total_envs // len(discovered)
        block_multiple = spec.group_size * spec.world_size
        if per_task % block_multiple:
            raise TrainingContractError(
                "E_TASK_BALANCE",
                f"per-task envs={per_task} must be divisible by group_size*world_size="
                f"{block_multiple}",
            )

        registry_rows = []
        compiled: list[CompiledTaskRuntime] = []
        for slot, (adapter, task) in enumerate(discovered):
            runtime_dict = dict(adapter.compile_task(task))
            _canonical_json(runtime_dict)
            registry_rows.append(
                {
                    "adapter_id": adapter.adapter_id,
                    "descriptor": asdict(task),
                    "runtime": runtime_dict,
                }
            )
            compiled.append(
                CompiledTaskRuntime(
                    descriptor=task,
                    slot=slot,
                    num_envs=per_task,
                    runtime=MappingProxyType(runtime_dict),
                )
            )

        registry_sha = _sha256(registry_rows)
        plan_rows = {
            "registry_sha256": registry_sha,
            "total_envs": spec.total_envs,
            "group_size": spec.group_size,
            "world_size": spec.world_size,
            "physics_solver": spec.physics_solver,
            "checkpoint": asdict(spec.checkpoint) if spec.checkpoint else None,
            "tasks": [
                {
                    "canonical_id": task.descriptor.canonical_id,
                    "slot": task.slot,
                    "num_envs": task.num_envs,
                    "runtime": dict(task.runtime),
                }
                for task in compiled
            ],
        }
        return PreparedRun(
            tasks=tuple(compiled),
            registry_sha256=registry_sha,
            plan_sha256=_sha256(plan_rows),
            total_envs=spec.total_envs,
        )

    @staticmethod
    def run(plan: PreparedRun, runner: Callable[[PreparedRun], Any]) -> Any:
        if not isinstance(plan, PreparedRun):
            raise TrainingContractError("E_PLAN_TYPE", "run() requires PreparedRun")
        return runner(plan)


def _expand_task_slots(task_slots: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    slots = torch.as_tensor(task_slots, device=target.device)
    if slots.ndim == 1 and target.ndim >= 2 and slots.shape[0] == target.shape[-1]:
        slots = slots.reshape((1,) * (target.ndim - 1) + (-1,)).expand_as(target)
    if slots.shape != target.shape:
        raise TrainingContractError(
            "E_TASK_SLOT_SHAPE",
            f"task_slots {tuple(slots.shape)} do not match target {tuple(target.shape)}",
        )
    return slots.to(torch.long)


def compute_taskwise_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    valid: torch.Tensor,
    task_slots: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    normalize_advantages: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite, masked fp32 GAE with per-task normalization.

    Shapes are ``rewards/valid=[T,B]`` and ``values/dones=[T+1,B]``.
    Invalid rows are quarantined to zero. A non-finite value is tolerated only
    when no valid transition can read it.
    """

    rewards = torch.as_tensor(rewards).float()
    values = torch.as_tensor(values, device=rewards.device).float()
    dones = torch.as_tensor(dones, device=rewards.device).bool()
    valid = torch.as_tensor(valid, device=rewards.device).bool()
    if rewards.ndim != 2 or valid.shape != rewards.shape:
        raise TrainingContractError(
            "E_GAE_SHAPE", "rewards and valid must have identical [T,B] shape"
        )
    expected_full = (rewards.shape[0] + 1, rewards.shape[1])
    if values.shape != expected_full or dones.shape != expected_full:
        raise TrainingContractError(
            "E_GAE_SHAPE",
            f"values/dones must be {expected_full}, got {tuple(values.shape)}/"
            f"{tuple(dones.shape)}",
        )
    slots = _expand_task_slots(task_slots, rewards)

    if bool((valid & ~torch.isfinite(rewards)).any()):
        raise TrainingContractError(
            "E_NONFINITE_REWARD", "a valid transition contains non-finite reward"
        )
    if bool((valid & ~torch.isfinite(values[:-1])).any()):
        raise TrainingContractError(
            "E_NONFINITE_VALUE", "a valid transition contains non-finite value"
        )

    continuation = torch.zeros_like(valid)
    if rewards.shape[0] > 1:
        continuation[:-1] = valid[1:] & ~dones[1:-1]
    continuation[-1] = ~dones[-1]
    required_bootstrap = valid & continuation
    if bool((required_bootstrap & ~torch.isfinite(values[1:])).any()):
        raise TrainingContractError(
            "E_NONFINITE_BOOTSTRAP",
            "a live valid transition requires a non-finite bootstrap value",
        )

    clean_rewards = torch.where(valid, rewards, torch.zeros_like(rewards))
    clean_values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
    raw_advantages = torch.zeros_like(clean_rewards)
    gae = torch.zeros(rewards.shape[1], dtype=torch.float32, device=rewards.device)
    for step in reversed(range(rewards.shape[0])):
        live = continuation[step]
        delta = (
            clean_rewards[step]
            + float(gamma) * clean_values[step + 1] * live
            - clean_values[step]
        )
        gae = delta + float(gamma) * float(gae_lambda) * live * gae
        gae = torch.where(valid[step], gae, torch.zeros_like(gae))
        raw_advantages[step] = gae
    returns = torch.where(
        valid, raw_advantages + clean_values[:-1], torch.zeros_like(raw_advantages)
    )

    advantages = raw_advantages.clone()
    if normalize_advantages:
        for slot in torch.unique(slots[valid]):
            mask = valid & (slots == slot)
            rows = raw_advantages[mask]
            mean = rows.mean()
            std = rows.std(unbiased=False)
            if rows.numel() == 1 or not bool(torch.isfinite(std)) or float(std) <= eps:
                advantages[mask] = 0.0
            else:
                advantages[mask] = (rows - mean) / (std + eps)
    advantages = torch.where(valid, advantages, torch.zeros_like(advantages))
    if not bool(torch.isfinite(advantages).all() and torch.isfinite(returns).all()):
        raise TrainingContractError(
            "E_GAE_OUTPUT", "GAE produced non-finite output after quarantine"
        )
    return advantages, returns


def task_balanced_mean(
    losses: torch.Tensor, valid: torch.Tensor, task_slots: torch.Tensor
) -> torch.Tensor:
    """Mean within each task, then mean across tasks with valid samples."""

    losses = torch.as_tensor(losses).float()
    valid = torch.as_tensor(valid, device=losses.device).bool()
    if valid.shape != losses.shape:
        raise TrainingContractError(
            "E_LOSS_SHAPE", "losses and valid must have identical shape"
        )
    slots = _expand_task_slots(task_slots, losses)
    if not bool(valid.any()):
        raise TrainingContractError("E_NO_VALID_SAMPLES", "batch has no valid samples")
    if bool((valid & ~torch.isfinite(losses)).any()):
        raise TrainingContractError(
            "E_NONFINITE_LOSS", "a valid sample contains non-finite loss"
        )
    means = [losses[valid & (slots == slot)].mean() for slot in torch.unique(slots[valid])]
    return torch.stack(means).mean()


@dataclass(frozen=True)
class ParameterRoleManifest:
    actor: tuple[str, ...]
    critic: tuple[str, ...]

    def validate(self, trainable_names: Sequence[str]) -> None:
        names = tuple(trainable_names)
        if len(names) != len(set(names)):
            raise TrainingContractError(
                "E_PARAMETER_NAME_DUPLICATE", "trainable parameter names are not unique"
            )
        actor, critic = set(self.actor), set(self.critic)
        overlap = actor & critic
        if overlap:
            raise TrainingContractError(
                "E_PARAMETER_ROLE_OVERLAP", f"parameters have two roles: {sorted(overlap)}"
            )
        if not actor or not critic:
            raise TrainingContractError(
                "E_PARAMETER_ROLE_EMPTY", "actor and critic roles must both be non-empty"
            )
        expected, assigned = set(names), actor | critic
        if expected != assigned:
            raise TrainingContractError(
                "E_PARAMETER_ROLE_COVERAGE",
                f"missing={sorted(expected-assigned)} extra={sorted(assigned-expected)}",
            )


def resolve_wrapped_parameter_role(
    wrapped_name: str, roles: Mapping[str, Sequence[str]]
) -> str:
    """Resolve an FSDP-prefixed name against a pre-wrap role manifest.

    FSDP may prepend implementation-owned path components. Suffix matching is
    accepted only when it yields exactly one role; ambiguity and absence fail
    closed instead of falling back to a parameter-name heuristic.
    """
    hits = []
    for role in ("actor", "critic"):
        for original in roles.get(role, ()):
            if wrapped_name == original or wrapped_name.endswith("." + original):
                hits.append(role)
    if len(hits) != 1:
        raise TrainingContractError(
            "E_PARAMETER_ROLE_RESOLUTION",
            f"wrapped parameter {wrapped_name!r} resolved to roles {hits}",
        )
    return hits[0]
