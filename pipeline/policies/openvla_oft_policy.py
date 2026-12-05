"""OpenVLA-OFT policy bridge for `MJWarpLiberoEnv` -- cross-architecture control.

Why (FIX_REPORT.md §11): every MJWarp-side number this investigation has ever
produced -- including the four-suite table and the t0 deep-dive -- used
TurboVLA. This bridges the OFFICIAL, public
`moojink/openvla-7b-oft-finetuned-libero-10` checkpoint (a completely
different architecture: openvla-7b LLM backbone + L1-regression continuous
action head + proprio projector, NOT TurboVLA's DINOv3+BERT) into the same
`predict_action_batch(env_obs, ...)` contract `rlinf_turbovla_policy.py`
implements, so it can run through the exact same `MJWarpLiberoEnv`/
`chunk_step` loop `preflight/closed_loop_video.py` already uses for t0. If
t0 is bad under a totally different architecture too, that is real evidence
the problem lives in the MJWarp deployment/scene, not in TurboVLA specifically
-- the same logic §11's official-vs-fine-tuned-TurboVLA test already applied
one level down (same architecture, different training).

This reuses openvla-oft's OWN preprocessing/inference code directly
(`experiments.robot.*`, imported from the vendored `/root/openvla-oft`
checkout) rather than reimplementing it. `rlinf_turbovla_policy.py`'s own
history is a direct warning against re-deriving normalization by hand: its
`_to_env_action` conversion "shipped WITHOUT it... scored 0/32 on libero_10
[2,3,8,9] where the same checkpoint reaches ~51% through the residual
adapter... only running an experiment through this path caught it."
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch

OPENVLA_OFT_ROOT = os.environ.get("OPENVLA_OFT_ROOT", "/root/openvla-oft")
if OPENVLA_OFT_ROOT not in sys.path:
    sys.path.insert(0, OPENVLA_OFT_ROOT)

from experiments.robot.robot_utils import (  # noqa: E402
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
)
from experiments.robot.openvla_utils import (  # noqa: E402
    get_action_head,
    get_processor,
    get_proprio_projector,
    get_vla_action,
    resize_image_for_policy,
)


@dataclass
class OpenVLAOFTConfig:
    """Duck-typed stand-in for `run_libero_eval.py`'s `GenerateConfig` --
    only the fields `initialize_model`/`get_vla_action` actually read.
    Defaults match the official `openvla-7b-oft-finetuned-libero-10`
    release's own training recipe (dual camera, proprio, L1-regression
    continuous action head, no FiLM, no diffusion) -- see that repo's
    `README.md` and `config.json`.
    """
    pretrained_checkpoint: str
    #: Frame orientation convention of whatever env feeds this policy. NO
    #: DEFAULT ON PURPOSE -- `rlinf_turbovla_policy.make_obs_bridge` learned
    #: this the expensive way: "this bridge originally applied nothing.
    #: Measured cost of that omission: 0/16 successes at 300 steps with a
    #: checkpoint that scores ~90% CPU-strict on the same suite." A default
    #: only moves the silence one level up -- the caller feeding CPU frames
    #: would inherit the MJWarp convention without noticing. Callers state it.
    #:   "mjwarp_hflip"  MJWarp renderer  -> policy convention
    #:   "libero_rot180" CPU OffScreenRenderEnv -> policy convention
    #:   "none"          already in policy convention
    image_transform: str = ""
    unnorm_key: str = "libero_10_no_noops"
    model_family: str = "openvla"
    use_l1_regression: bool = True
    use_diffusion: bool = False
    use_film: bool = False
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    load_in_8bit: bool = False
    load_in_4bit: bool = False


class OpenVLAOFTPolicy:
    """Implements the same `predict_action_batch` contract as
    `rlinf_turbovla_policy.py`'s residual actor, for a single env
    (batch size 1) -- `preflight/closed_loop_video.py` only ever calls
    this with one env.
    """

    # Same RLinf env_obs contract rlinf_turbovla_policy.py's `_unpack`
    # documents: raw images, RAW (unnormalized) proprio.
    RLINF_OBS_KEYS = ("main_images", "wrist_images", "states", "task_descriptions")

    def __init__(self, cfg: OpenVLAOFTConfig):
        self.cfg = cfg
        self.model = get_model(cfg)
        # check_unnorm_key's own assertion, reproduced here rather than
        # imported: run_libero_eval.py's version also prints available keys
        # on mismatch, which is worth keeping since a typo'd unnorm_key
        # would otherwise fail deep inside get_vla_action with a bare KeyError.
        if cfg.unnorm_key not in self.model.norm_stats:
            raise ValueError(
                f"unnorm_key {cfg.unnorm_key!r} not in checkpoint's norm_stats "
                f"(available: {sorted(self.model.norm_stats.keys())})"
            )
        self.proprio_projector = (
            get_proprio_projector(cfg, self.model.llm_dim, proprio_dim=8)
            if cfg.use_proprio else None
        )
        self.action_head = (
            get_action_head(cfg, self.model.llm_dim)
            if (cfg.use_l1_regression or cfg.use_diffusion) else None
        )
        self.processor = get_processor(cfg) if cfg.model_family == "openvla" else None
        self.resize_size = get_image_resize_size(cfg)

        # `env/image_orientation.py` is the one table every policy bridge
        # resolves against, so two bridges cannot drift on what
        # "mjwarp_hflip" means.
        from image_orientation import IMAGE_TRANSFORMS
        if cfg.image_transform not in IMAGE_TRANSFORMS:
            raise ValueError(
                f"image_transform must be stated explicitly, one of "
                f"{sorted(IMAGE_TRANSFORMS)}; got {cfg.image_transform!r}. "
                f"MJWarp and LIBERO frames differ in orientation and a wrong "
                f"choice produces plausible actions with every episode failing."
            )
        # Table entries are written for a BATCH (N,H,W,C); this policy handles
        # one frame at a time, so index into a length-1 batch.
        self._xform = lambda a: IMAGE_TRANSFORMS[cfg.image_transform](a[None])[0]

    @staticmethod
    def _to_hwc_uint8(img) -> np.ndarray:
        arr = img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8) if arr.max() <= 1.5 else arr.astype(np.uint8)
        return arr

    def predict_action_batch(
        self,
        env_obs: Optional[Mapping[str, Any]] = None,
        do_sample: bool = False,
        calculate_logprobs: bool = False,
        calculate_values: bool = False,
        **kwargs,
    ):
        """Rollout step. Returns `(chunk_actions, result)` -- `chunk_actions`
        shaped `(1, chunk_len, 7)`, matching what `closed_loop_video.py`'s
        `env.chunk_step(act)` expects (it reads `n_chunk = actions.shape[1]`,
        generic to whatever chunk length is passed -- confirmed against
        `mjwarp_libero_env.py:1417`, not hardcoded to TurboVLA's 12).
        `do_sample` is accepted but ignored: `get_vla_action` always calls
        `predict_action(..., do_sample=False)` (OFT's action head is a
        deterministic L1-regression head, there is no sampling temperature
        to route through).
        """
        if env_obs is None:
            raise ValueError("predict_action_batch needs env_obs")
        if not all(k in env_obs for k in self.RLINF_OBS_KEYS):
            raise RuntimeError(
                f"OpenVLAOFTPolicy only accepts the RLinf env_obs contract "
                f"{self.RLINF_OBS_KEYS}, got keys={list(env_obs.keys())}"
            )
        primary = self._xform(self._to_hwc_uint8(env_obs["main_images"][0]))
        wrist = self._xform(self._to_hwc_uint8(env_obs["wrist_images"][0]))
        state = env_obs["states"][0]
        state = state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)
        task_description = env_obs["task_descriptions"][0]

        observation = {
            "full_image": resize_image_for_policy(primary, self.resize_size),
            "wrist_image": resize_image_for_policy(wrist, self.resize_size),
            "state": state,
        }

        # get_vla_action returns List[np.ndarray], one (7,) array per chunk
        # step, already de-normalized to env units via vla.norm_stats
        # internally -- see that function's own docstring/return contract.
        actions = get_vla_action(
            self.cfg, self.model, self.processor, observation, task_description,
            action_head=self.action_head, proprio_projector=self.proprio_projector,
            use_film=self.cfg.use_film,
        )

        # Same postprocessing run_libero_eval.py's `process_action` applies
        # before handing an action to the env -- gripper [0,1]->[-1,1], then
        # inverted for model_family=="openvla" (OpenVLA's dataloader flips
        # the gripper sign vs. the LIBERO/robosuite convention).
        processed = []
        for a in actions:
            a = normalize_gripper_action(np.asarray(a), binarize=True)
            a = invert_gripper_action(a)
            processed.append(a)
        action_arr = np.stack(processed, axis=0)  # (chunk, 7)
        action_tensor = torch.from_numpy(action_arr).float().unsqueeze(0)  # (1, chunk, 7)
        return action_tensor, {}


def build_from_cfg(pretrained_checkpoint: str, *, image_transform: str,
                   **overrides) -> OpenVLAOFTPolicy:
    """`image_transform` is keyword-only and required -- see OpenVLAOFTConfig."""
    cfg = OpenVLAOFTConfig(pretrained_checkpoint=pretrained_checkpoint,
                           image_transform=image_transform, **overrides)
    return OpenVLAOFTPolicy(cfg)


__all__ = ["OpenVLAOFTConfig", "OpenVLAOFTPolicy", "build_from_cfg"]
