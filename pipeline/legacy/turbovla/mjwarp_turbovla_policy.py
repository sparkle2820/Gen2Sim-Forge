"""TurboVLA behind the interface `flow_mjwarp_frozen_eval.py` already calls.

The evaluator touches a policy through a small surface:

    condition    = policy.encode_observation(main, wrist, proprio, task_text,
                                             observation_source="mjwarp"|"cpu")
    action_chunk = policy.action_chunk(condition, latent=...)   # (N, H, action_dim)

plus the attributes `action_horizon / pred_horizon / action_dim / compute_dtype /
image_transform / source_epoch`, `eval()`, `parameters()` and `noise_pred_net`.
Everything else in that 1387-line file is policy-agnostic, so a shim is enough --
no fork of the evaluator.

TurboVLA has no separate encode step (one forward produces the chunk), so
`encode_observation` stashes the batch and `action_chunk` does the work.  The
stash is single-use: consuming it clears it, and calling `action_chunk` twice
raises rather than silently re-using stale observations.

THREE semantic mismatches are made loud rather than absorbed, because each one
fails in the worst way -- the policy runs, the actions look plausible, and every
episode fails (docs/07 section 2.1 paid for that lesson once):

1. `latent` (paired-episode noise) is flow-matching-specific.  TurboVLA's
   sampling is not driven by an injected latent, so pairing would be a lie.
   Passing a non-None latent raises.
2. Chunk length is 12 (`num_open_loop_steps 12` in TurboVLA's own protocol), not
   the flow policy's 16/8.  Exposed as such so the evaluator's own
   `action_horizon` assert fires on a mismatch instead of silently truncating.
3. Image convention.  The evaluator hands over float `(N, 3, H, W)` in [0, 1];
   TurboVLA wants uint8 `(N, H, W, 3)` and applies `rotate_libero_image` (180 deg)
   to LIBERO observations.  The transform is named explicitly, never implied.
"""

from __future__ import annotations

import numpy as np
import torch

from turbovla_batch_policy import IMAGE_TRANSFORMS, TurboVLABatchPolicy

__all__ = ["MJWarpTurboVLAPolicy"]


class MJWarpTurboVLAPolicy:
    def __init__(
        self,
        batch_policy: TurboVLABatchPolicy,
        *,
        device,
        chunk: int = 12,
        action_dim: int = 7,
        compute_dtype=torch.bfloat16,
        image_transform: str = "mjwarp_hflip",
        source_tag: str = "turbovla",
        ignore_latent: bool = False,
    ) -> None:
        if image_transform not in IMAGE_TRANSFORMS:
            raise ValueError(
                f"unknown image_transform {image_transform!r}; "
                f"choose from {sorted(IMAGE_TRANSFORMS)}"
            )
        self._policy = batch_policy
        self.device_ref = device
        self.action_horizon = int(chunk)
        self.pred_horizon = int(chunk)
        self.action_dim = int(action_dim)
        self.compute_dtype = compute_dtype
        self.image_transform = image_transform
        self.source_epoch = source_tag
        # The evaluator always builds a latent (global_stream draws torch.rand),
        # so refusing every latent would block even the modes where it is merely
        # unused sampling noise.  What must never happen is reporting a run as
        # PAIRED when the policy cannot pair.  So the caller acknowledges once,
        # at construction, and paired_episode is rejected there -- at startup,
        # not at the first control step.
        self.ignore_latent = bool(ignore_latent)
        self._pending = None

        # The evaluator probes one parameter to record dtype/device provenance
        # and later re-checks it to prove the weights never moved.  TurboVLA has
        # no `noise_pred_net`, and `TurboVLAPolicy` is a plain wrapper, not an
        # nn.Module -- the actual network is `TurboVLAPolicy.model`.  Resolve it
        # explicitly and fail loudly rather than handing back something without
        # `.parameters()`.
        inner = getattr(batch_policy, "policy", batch_policy)
        module = getattr(inner, "model", None)
        if module is None or not hasattr(module, "parameters"):
            raise TypeError(
                "could not find the nn.Module inside "
                f"{type(inner).__name__}; expected `.model` with .parameters()")
        self.noise_pred_net = module

    # -- lifecycle the evaluator expects -----------------------------------
    def eval(self):
        self.noise_pred_net.eval()
        return self

    def parameters(self):
        return self.noise_pred_net.parameters()

    # -- observation --------------------------------------------------------
    @staticmethod
    def _to_uint8_hwc(images: torch.Tensor) -> np.ndarray:
        """(N,3,H,W) float in [0,1]  ->  (N,H,W,3) uint8, contiguous."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected (N,3,H,W), got {tuple(images.shape)}")
        arr = images.detach().to(torch.float32).cpu().numpy()
        arr = np.transpose(arr, (0, 2, 3, 1))
        # torch2numpy of a permuted view is non-contiguous; TurboVLA's transforms
        # and torch.from_numpy both reject negative/awkward strides.
        return np.ascontiguousarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))

    def encode_observation(
        self,
        main_image,
        wrist_image,
        proprio,
        task_text,
        *,
        observation_source: str = "cpu",
    ):
        if observation_source not in ("cpu", "mjwarp"):
            raise ValueError(
                f"observation_source must be cpu|mjwarp, got {observation_source!r}")
        batch = main_image.shape[0]
        if wrist_image.shape[0] != batch or tuple(proprio.shape) != (batch, 8):
            raise ValueError(
                f"observation batch mismatch: main={tuple(main_image.shape)}, "
                f"wrist={tuple(wrist_image.shape)}, proprio={tuple(proprio.shape)}")

        primary = self._to_uint8_hwc(main_image)
        wrist = self._to_uint8_hwc(wrist_image)
        states = proprio.detach().to(torch.float32).cpu().numpy()
        instructions = [task_text] * batch if isinstance(task_text, str) else list(task_text)
        if len(instructions) != batch:
            raise ValueError(
                f"need one instruction per world: {len(instructions)} != {batch}")

        self._pending = (primary, wrist, instructions, states, observation_source)
        # The evaluator only forwards this object to action_chunk; carrying the
        # batch size keeps its shape assertions meaningful.
        return torch.empty((batch, 0), device=self.device_ref, dtype=self.compute_dtype)

    # -- action -------------------------------------------------------------
    def action_chunk(self, condition, *, latent=None, inference_steps=None,
                     gradient_checkpointing=False):
        if latent is not None and not self.ignore_latent:
            raise ValueError(
                "TurboVLA does not consume an injected latent, so paired-episode "
                "noise cannot be reproduced -- reporting it as paired would be "
                "false. Construct the shim with ignore_latent=True (only valid "
                "for non-paired noise modes).")
        if gradient_checkpointing:
            raise ValueError("gradient checkpointing is not supported by this shim")
        if self._pending is None:
            raise RuntimeError(
                "action_chunk called without a fresh encode_observation -- the "
                "stash is single-use so stale observations cannot be reused.")
        primary, wrist, instructions, states, _src = self._pending
        self._pending = None

        actions = self._policy.act(primary, wrist, instructions, states,
                                   execute_steps=self.action_horizon)
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 3 or actions.shape[0] != len(instructions):
            raise ValueError(f"unexpected action shape {actions.shape}")
        if actions.shape[2] != self.action_dim:
            raise ValueError(
                f"action_dim mismatch: policy returned {actions.shape[2]}, "
                f"shim declares {self.action_dim}")
        return torch.from_numpy(actions).to(device=self.device_ref,
                                            dtype=self.compute_dtype)
