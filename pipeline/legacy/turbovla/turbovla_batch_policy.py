#!/usr/bin/env python3
"""Batched TurboVLA inference for the MJWarp GPU rollout harness (T4).

Why this exists
---------------
TurboVLA's three public entry points -- ``predict_normalized_action_chunk``,
``predict_env_action_chunk``, ``predict_env_action_chunk_from_obs`` -- are all
single-environment: each wraps its inputs as a one-element list and returns
``pred[0]``. Our harness steps **N=384 worlds at once**, so calling them in a
loop would issue 384 forward passes per control step.

The batching machinery is already there, one layer down:

    _build_batch(Sequence[img], Sequence[img], Sequence[state])
        -> {"dinov3": (B, 2, ...)}, states (B, 8)
    model(list_of_instructions, samples, states) -> (B, chunk, action_dim)

so this adapter bypasses the single-env wrappers and drives that layer directly.
Nothing is reimplemented: the transforms below are the same functions from
``turbovla.evaluation.policy``, applied over a batch.

Observation compatibility (checked, not assumed)
------------------------------------------------
``WarpFlowObservation.proprio`` returns ``(N, 8)`` laid out as
``position(3) + axis_angle(3) + gripper_qpos(2)``. TurboVLA's
``state_from_libero_obs`` builds ``eef_pos(3) + quat2axisangle(quat)(3) +
gripper_qpos(2)``. Same layout, same order -- the two pipelines agree without a
permutation. Camera names match too (``agentview`` / ``robot0_eye_in_hand``).

The one thing that does NOT carry over is image orientation. TurboVLA applies
``rotate_libero_image`` (a 180 deg flip) to LIBERO observations; MJWarp images
arrive in their own convention. ``image_transform`` makes that explicit rather
than burying a silent flip -- getting it wrong yields a policy that runs, emits
plausible actions, and fails every episode.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = ["TurboVLABatchPolicy", "IMAGE_TRANSFORMS"]

# MJWarp's renderer and LIBERO's differ in orientation, and the correct
# composition depends on where the frames came from. Named here so a caller
# states the convention instead of inheriting whatever happened to work once.
IMAGE_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    # LIBERO OffScreenRenderEnv frames, matching TurboVLA's own evaluator.
    "libero_rot180": lambda a: a[:, ::-1, ::-1],
    # MJWarp frames already in policy convention (see collect_mjwarp_vision_pairs:
    # `mjwarp_policy_transform = hflip`).
    "mjwarp_hflip": lambda a: a[:, :, ::-1],
    "none": lambda a: a,
}


class TurboVLABatchPolicy:
    """Drive ``turbovla`` over a batch of worlds in one forward pass.

    Parameters
    ----------
    policy:
        A constructed ``turbovla.evaluation.policy.TurboVLAPolicy``.
    image_transform:
        Key into :data:`IMAGE_TRANSFORMS`, or a callable taking ``(N, H, W, 3)``
        and returning the same shape. Applied to both camera streams.
    """

    def __init__(self, policy, image_transform: str | Callable = "mjwarp_hflip") -> None:
        self.policy = policy
        if callable(image_transform):
            self._xform = image_transform
            self._xform_name = getattr(image_transform, "__name__", "custom")
        else:
            if image_transform not in IMAGE_TRANSFORMS:
                raise KeyError(
                    f"unknown image_transform {image_transform!r}; "
                    f"choose from {sorted(IMAGE_TRANSFORMS)} or pass a callable")
            self._xform = IMAGE_TRANSFORMS[image_transform]
            self._xform_name = image_transform

    # ------------------------------------------------------------------ #

    def predict_normalized(
        self,
        primary: np.ndarray,
        wrist: np.ndarray,
        instructions: Sequence[str],
        states: np.ndarray,
    ) -> np.ndarray:
        """``(N,H,W,3) x2 + N instructions + (N,8) -> (N, chunk, action_dim)``."""
        import torch

        primary = np.asarray(primary)
        wrist = np.asarray(wrist)
        states = np.asarray(states, dtype=np.float32)
        n = len(primary)
        if len(wrist) != n or len(states) != n or len(instructions) != n:
            raise ValueError(
                f"batch sizes disagree: primary={len(primary)} wrist={len(wrist)} "
                f"states={len(states)} instructions={len(instructions)}")
        if states.ndim != 2 or states.shape[1] != 8:
            raise ValueError(f"states must be (N, 8) -- eef_pos(3)+axis_angle(3)+"
                             f"gripper(2) -- got {states.shape}")

        primary = np.ascontiguousarray(self._xform(primary))
        wrist = np.ascontiguousarray(self._xform(wrist))

        samples, state_t = self.policy._build_batch(list(primary), list(wrist), list(states))
        samples, state_t = self.policy._prepare_model_inputs(samples, state_t)
        with torch.inference_mode():
            pred = self.policy.model(list(instructions), samples, state_t)
        return pred.detach().float().cpu().numpy()

    def act(
        self,
        primary: np.ndarray,
        wrist: np.ndarray,
        instructions: Sequence[str],
        states: np.ndarray,
        execute_steps: int | None = None,
    ) -> np.ndarray:
        """Environment-space actions, ``(N, steps, 7)``.

        Applies the same per-row ``sanitize_pred_chunk`` and
        ``normalized_action_to_env_action`` that the single-env path uses, so a
        batched call and a loop of single calls agree exactly -- which
        ``test_turbovla_batch_policy.py`` asserts rather than assumes.
        """
        from turbovla.evaluation.policy import (
            normalized_action_to_env_action,
            sanitize_pred_chunk,
        )

        pred = self.predict_normalized(primary, wrist, instructions, states)
        out = []
        for row_chunk in pred:
            chunk = sanitize_pred_chunk(row_chunk)
            env_chunk = np.stack([normalized_action_to_env_action(r) for r in chunk], axis=0)
            if execute_steps is not None:
                env_chunk = env_chunk[: int(execute_steps)]
            out.append(env_chunk.astype(np.float32))
        lengths = {len(c) for c in out}
        if len(lengths) != 1:
            # sanitize_pred_chunk drops malformed rows, so a batch can come back
            # ragged. Stacking would raise deep inside numpy with no context.
            raise RuntimeError(
                f"ragged action chunks across the batch: lengths={sorted(lengths)}; "
                f"some rows were dropped by sanitize_pred_chunk")
        return np.stack(out, axis=0)

    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return f"TurboVLABatchPolicy(image_transform={self._xform_name!r})"
