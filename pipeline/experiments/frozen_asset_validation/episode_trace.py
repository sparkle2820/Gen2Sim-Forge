"""Scoped LIBERO instrumentation; benchmark functions retain their return values.

The caller supplies exact MuJoCo body/site names from its task metadata. This
module imports neither LIBERO nor MuJoCo and performs no evaluation at import.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


class TraceContractError(RuntimeError):
    """Instrumentation cannot produce the promised complete geometry record."""


def _array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size != int(np.prod(shape)):
        raise TraceContractError(f"{label}: expected shape {shape}, got {array.shape}")
    array = array.reshape(shape)
    if not np.all(np.isfinite(array)):
        raise TraceContractError(f"{label}: non-finite value")
    return array


def official_box_diagnostic(position: Any, rotation: Any, size: Any, other: Any) -> dict:
    """Recompute installed SiteObject.in_box bounds, including its abs(R @ h).

    ``size`` is the installed predicate's half extent. This diagnostic deliberately
    reproduces that predicate, including its world-z lower-bound tolerance.
    """
    position = _array(position, (3,), "position")
    rotation = _array(rotation, (3, 3), "rotation")
    size = _array(size, (3,), "size")
    other = _array(other, (3,), "other_position")
    half_extent_world = np.abs(rotation @ size)
    lower = position - half_extent_world
    upper = position + half_extent_world
    lower[2] -= 0.01
    margin_lower, margin_upper = other - lower, upper - other
    return {
        "position": position.tolist(), "rotation": rotation.tolist(),
        "size_half_extent": size.tolist(),
        "half_extent_world": half_extent_world.tolist(),
        "other_position": other.tolist(),
        "lower": lower.tolist(), "upper": upper.tolist(),
        "margin_lower": margin_lower.tolist(), "margin_upper": margin_upper.tolist(),
        "recomputed_result": bool(np.all(other > lower) and np.all(other < upper)),
    }


_MISSING = object()
_ACTIVE_TRACE: EpisodeTrace | None = None


def task_goal_geometry(env: Any) -> tuple[dict[str, str], dict[str, str]]:
    """Select exact simulator names from LIBERO's parsed goal-state references.

    Region parents are included as bodies. Articulated-object goals therefore
    retain their parent body even when their goal argument names a site.
    """
    seen: set[int] = set()
    core = env
    while not hasattr(core, "parsed_problem"):
        if id(core) in seen or not hasattr(core, "env"):
            raise TraceContractError("LIBERO parsed_problem unavailable")
        seen.add(id(core))
        core = core.env
    if "goal_state" not in core.parsed_problem:
        raise TraceContractError("LIBERO parsed_problem lacks goal_state")

    def names(tree: Any) -> set[str]:
        if isinstance(tree, str):
            return {tree}
        if isinstance(tree, (tuple, list)):
            return set().union(*(names(child) for child in tree)) if tree else set()
        raise TraceContractError(f"unsupported goal-state node: {type(tree).__name__}")

    tokens = names(core.parsed_problem["goal_state"])
    object_names = tokens.intersection(core.obj_body_id)
    region_names = tokens.intersection(core.object_sites_dict)
    for region_name in region_names:
        parent = core.object_sites_dict[region_name].parent_name
        if parent in core.obj_body_id:
            object_names.add(parent)
    if not object_names:
        raise TraceContractError("goal state resolves to no object/fixture bodies")
    bodies = {name: str(core.get_object(name).root_body) for name in sorted(object_names)}
    sites = {name: str(core.object_sites_dict[name].name) for name in sorted(region_names)}
    return bodies, sites


class EpisodeTrace:
    """Trace one episode and restore both hooks on every exit path.

    ``key`` requires arm, task_id, init_state_index and episode_id. Names map
    semantic object/region labels to exact simulator names, not prefixes. Sink
    receives JSON-compatible dictionaries. One ``step`` row follows each
    successful physical env.step. Predicate rows refer to that step index when
    called inside it, or to phase ``setup`` during env.reset/set_init_state.

    Some upstream evaluators catch Exception. Always call raise_if_failed() after
    their run_episode returns; it promotes any latched instrumentation failure.
    """

    def __init__(
        self, env: Any, *, key: Mapping[str, Any], body_names: Mapping[str, str],
        site_names: Mapping[str, str], predicate_owner: type | None,
        sink: Callable[[dict], None], warmup_steps: int = 0,
    ) -> None:
        required = {"arm", "task_id", "init_state_index", "episode_id"}
        if not required.issubset(key):
            raise TraceContractError(f"key missing {sorted(required - set(key))}")
        if set(key) & {"kind", "step_index", "phase", "schema_version"}:
            raise TraceContractError("key contains reserved record fields")
        if not body_names:
            raise TraceContractError("body_names must contain every goal object")
        if len(set(body_names.values())) != len(body_names):
            raise TraceContractError("body_names aliases must refer to distinct exact bodies")
        if warmup_steps < 0:
            raise TraceContractError("warmup_steps must be nonnegative")
        self.env, self.key = env, dict(key)
        self.body_names, self.site_names = dict(body_names), dict(site_names)
        self.predicate_owner, self.sink = predicate_owner, sink
        self.warmup_steps, self.step_index = warmup_steps, 0
        self.error: BaseException | None = None
        self._inside_step = False
        self._entered = False
        self._step_attribute: Any = _MISSING
        self._original_predicate: Any = None
        self._model: Any = None
        self._body_ids: dict[str, int] = {}
        self._site_ids: dict[str, int] = {}

    def _base(self, kind: str) -> dict:
        phase = "setup" if not self._inside_step else (
            "warmup" if self.step_index < self.warmup_steps else "policy")
        return {"schema_version": 1, **self.key, "kind": kind,
                "step_index": self.step_index if self._inside_step else None, "phase": phase}

    def _emit(self, record: dict) -> None:
        try:
            self.sink(record)
        except Exception as exc:
            self.error = exc
            raise TraceContractError("trace sink failed") from exc

    @staticmethod
    def _id(model: Any, kind: str, name: str) -> int:
        try:
            resolver = getattr(model, f"{kind}_name2id", None)
            if callable(resolver):
                object_id = int(resolver(name))
            else:
                # Native MuJoCo named access avoids hard-coded object enums.
                object_id = int(getattr(model, kind)(name).id)
            if object_id < 0:
                raise ValueError("negative object id")
            return object_id
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            raise TraceContractError(f"exact {kind} name missing: {name!r}") from exc

    def _geometry(self) -> dict:
        sim = self.env.sim
        model, data = sim.model, sim.data
        if model is not self._model:
            self._body_ids = {label: self._id(model, "body", name)
                              for label, name in self.body_names.items()}
            self._site_ids = {label: self._id(model, "site", name)
                              for label, name in self.site_names.items()}
            self._model = model
        body_positions = getattr(data, "body_xpos", None)
        body_rotations = getattr(data, "body_xmat", None)
        if body_positions is None:
            body_positions = data.xpos
        if body_rotations is None:
            body_rotations = data.xmat
        objects = {
            label: {"body_name": self.body_names[label], "body_id": object_id,
                    "position": _array(body_positions[object_id], (3,), label).tolist(),
                    "rotation": _array(body_rotations[object_id], (3, 3), label).tolist()}
            for label, object_id in self._body_ids.items()
        }
        regions = {
            label: {"site_name": self.site_names[label], "site_id": site_id,
                    "position": _array(data.site_xpos[site_id], (3,), label).tolist(),
                    "rotation": _array(data.site_xmat[site_id], (3, 3), label).tolist()}
            for label, site_id in self._site_ids.items()
        }
        time_s = float(data.time)
        if not np.isfinite(time_s):
            raise TraceContractError("simulator time is non-finite")
        return {"time_s": time_s, "objects": objects, "regions": regions}

    def __enter__(self) -> EpisodeTrace:
        global _ACTIVE_TRACE
        if _ACTIVE_TRACE is not None or self._entered:
            raise TraceContractError("an EpisodeTrace context is already active")
        original_step = self.env.step
        self._step_attribute = vars(self.env).get("step", _MISSING)
        owner = self.predicate_owner
        self._original_predicate = owner.in_box if owner is not None else None

        def step(*args: Any, **kwargs: Any) -> Any:
            self._inside_step = True
            try:
                if not args and "action" not in kwargs:
                    raise TraceContractError("env.step action argument missing")
                action = np.asarray(args[0] if args else kwargs["action"], dtype=float).copy()
                if action.ndim != 1 or not np.all(np.isfinite(action)):
                    raise TraceContractError("env.step action must be a finite vector")
                result = original_step(*args, **kwargs)
                if not isinstance(result, (tuple, list)) or len(result) != 4:
                    raise TraceContractError("LIBERO env.step must return (obs, reward, done, info)")
                record = self._base("step")
                record.update(self._geometry())
                record["done"] = bool(result[2])
                record["reward"] = float(result[1])
                record["action"] = action.tolist()
                record["policy_step_index"] = (
                    self.step_index - self.warmup_steps if self.step_index >= self.warmup_steps else None)
                self._emit(record)
                self.step_index += 1
                return result
            except Exception as exc:
                self.error = exc
                raise
            finally:
                self._inside_step = False

        original_predicate = self._original_predicate

        def in_box(site: Any, position: Any, rotation: Any, other: Any) -> Any:
            try:
                result = original_predicate(site, position, rotation, other)
                record = self._base("in_box")
                record.update(official_box_diagnostic(position, rotation, site.size, other))
                record["site_name"] = str(site.name)
                record["official_result"] = bool(result)
                geometry = self._geometry()
                record["time_s"] = geometry["time_s"]
                record["other_object_labels"] = [
                    label for label, pose in geometry["objects"].items()
                    if np.array_equal(np.asarray(pose["position"]), np.asarray(other))]
                if record["recomputed_result"] != bool(result):
                    raise TraceContractError("installed in_box differs from frozen diagnostic contract")
                self._emit(record)
                return result
            except Exception as exc:
                self.error = exc
                raise

        # Restore a partially installed context if an attribute setter fails.
        try:
            self.env.step = step
            if owner is not None:
                owner.in_box = in_box
        except BaseException:
            self._restore_step()
            raise
        _ACTIVE_TRACE = self
        self._entered = True
        return self

    def _restore_step(self) -> None:
        if self._step_attribute is _MISSING:
            if "step" in vars(self.env):
                delattr(self.env, "step")
        else:
            self.env.step = self._step_attribute

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        global _ACTIVE_TRACE
        try:
            self._restore_step()
        finally:
            if self.predicate_owner is not None:
                self.predicate_owner.in_box = self._original_predicate
            _ACTIVE_TRACE = None
            self._entered = False
        return False

    def raise_if_failed(self) -> None:
        """Promote a trace/step exception swallowed by an upstream evaluator."""
        if self.error is not None:
            raise TraceContractError("episode trace failed; episode is invalid") from self.error
