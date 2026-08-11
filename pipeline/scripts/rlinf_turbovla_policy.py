#!/usr/bin/env python3
"""TurboVLA as an RLinf embodiment policy (`rlinf/models/embodiment/turbovla/`).

Implements RLinf's `BasePolicy` contract around TurboVLA + the squashed-Gaussian
head from `turbovla_stochastic_head.py`:

    predict_action_batch(...) -> (chunk_actions, {"prev_logprobs", "prev_values",
                                                  "forward_inputs"})
    default_forward(..., compute_logprobs/entropy/values) -> {"logprobs",
                                                  "entropy", "values"}

The seam in TurboVLA is `encode_condition(instructions, samples) -> vl_tokens`
followed by `action_head(vl_tokens, state)`; this class splits exactly there so
the RL head sits on the same tokens the SFT head consumed.

## Why this is written rather than copied

`docs/12 §7` used to claim RLinf's OpenVLA-OFT adapter "adds a stochastic head
to an L1 regression head, there is a precedent to copy". Reading the source says
otherwise, and none of the three RLinf precedents transfers:

  * `openvla_oft` / `openvla` sample **discrete action tokens** from the base
    LLM (`n_action_bins`, temperature, top_k) and score them with
    `compute_logprobs_from_logits`. TurboVLA has no token head at all, so this
    path does not exist for us.
  * `starvla/action_heads/oft.py` puts a plain `Normal` on the action with a
    state-independent `actor_logstd` and **no tanh correction**. TurboVLA's head
    *ends* in `tanh`, so that density is mis-specified on our support.
  * `modules/gaussian_policy.GaussianPolicy` is a squashed Normal, but it builds
    its **own** MLP mean network (it is a SAC actor trained from scratch). Using
    it would discard the SFT action head -- i.e. throw away the 94.0% in-domain
    checkpoint that is the entire reason to start from SFT.

`action_head_rl` does exist in RLinf, but in `abot_m0` (a flow-matching model),
not in `openvla_oft`.

## Contract details worth stating

`forward_inputs` carries **`pre_tanh`**, mirroring how the OpenVLA-OFT adapter
carries `action_tokens`: the update pass must re-score the *same* sample, and
for a squashed Gaussian the recoverable quantity is the pre-squash draw, not the
action (`atanh` diverges at +/-1, exactly where a trained policy sits).

## Verification status

`test_rlinf_integration.py` runs against an **installed** RLinf (2.56.1 / ray
2.56.1) and passes 5/5: the module binds the real `BasePolicy` (not the fallback
below), the policy has no abstract methods left, dispatch through the real
`ForwardType.DEFAULT` reproduces the rollout log-prob, and
`register_model("turbovla", ...)` puts us in `EMBODIED_MODEL`.

⚫ **Still unverified**: RLinf's *trainer* has never been run against this policy.
What is proven is that the interface binds and round-trips, not that PPO/GRPO
converges. Do not read a green suite as "online RL works".
"""
from __future__ import annotations

import os
import sys
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from turbovla_stochastic_head import TurboVLAStochasticHead  # noqa: E402

try:                                     # RLinf is an optional import on purpose:
    from rlinf.models.embodiment.base_policy import (  # type: ignore
        BasePolicy, ForwardType,
    )
    _HAVE_RLINF = True
except Exception:                        # noqa: BLE001 - runs standalone too
    _HAVE_RLINF = False

    class BasePolicy:                    # minimal stand-in with the same shape
        def forward(self, forward_type=None, **kwargs):
            return self.default_forward(**kwargs)

    class ForwardType:                   # noqa: D101
        DEFAULT = "default"


class TurboVLAForRLActionPrediction(nn.Module, BasePolicy):
    """TurboVLA + squashed-Gaussian head + critic, in RLinf's policy shape.

    Args:
        model: a built `turbovla.models.turbovla.TurboVLA`.
        init_log_std / state_dependent_std / add_value_head: forwarded to the
            stochastic head.
        deterministic_eval: use the mean (i.e. exactly the SFT policy) when
            sampling is off.
    """

    def __init__(
        self,
        model: nn.Module,
        init_log_std: Optional[float] = None,
        state_dependent_std: bool = False,
        add_value_head: bool = True,
        deterministic_eval: bool = True,
        mean_clamp: Optional[float] = None,
    ) -> None:
        super().__init__()
        head = getattr(model, "action_head", None)
        if head is None:
            raise AttributeError("model has no .action_head; expected a TurboVLA")
        decoder = head.decoder
        hidden_dim = decoder.action_queries.weight.shape[1]
        horizon = decoder.action_queries.weight.shape[0]
        action_dim = decoder.action_projection.layers[-1].out_features

        self.model = model
        # `None` means "use the head's own default". Repeating the numeric
        # default here would be a second place for it to live -- exactly how
        # TurboVLA ended up with three learning rates that each defaulted to
        # 5e-5 and a `if x is None` fallback that could never fire (docs/12 §4).
        extra = {}
        if init_log_std is not None:
            extra["init_log_std"] = init_log_std
        if mean_clamp is not None:
            extra["mean_clamp"] = mean_clamp
        self.policy_head = TurboVLAStochasticHead(
            head, hidden_dim=hidden_dim, action_dim=action_dim, horizon=horizon,
            state_dependent_std=state_dependent_std, value_head=add_value_head,
            **extra,
        )
        self.action_dim = action_dim
        self.num_action_chunks = horizon
        self.deterministic_eval = bool(deterministic_eval)
        self._obs_bridge = None

    # ---- observation -> the tokens the SFT head consumed --------------------

    def _condition(self, instructions: Sequence[str], samples) -> torch.Tensor:
        cond = self.model.encode_condition(instructions, samples)
        dtype = self.model.action_head.decoder.action_queries.weight.dtype
        return cond.to(dtype=dtype)

    RLINF_OBS_KEYS = ("main_images", "wrist_images", "states", "task_descriptions")
    PACKED_KEYS = ("instruction_bytes", "samples_dinov3", "state", "pre_tanh")

    @staticmethod
    def _unpack_packed(fi: Mapping[str, Any]):
        """Undo `_pack_forward_inputs`. Kept next to the packer so the two cannot
        drift; `test_pack_roundtrip` asserts they are inverses."""
        return (
            decode_instructions(fi["instruction_bytes"]),
            {"dinov3": fi["samples_dinov3"]},
            fi["state"],
        )

    def _unpack(self, env_obs: Mapping[str, Any]):
        """Accept either TurboVLA-native inputs or RLinf's env observation.

        RLinf's `LiberoEnv._wrap_obs` emits
        `{main_images, wrist_images, states, task_descriptions}` with raw images
        and RAW proprio, while TurboVLA wants `{"dinov3": [B,V,3,H,W]}` and a
        proprio vector normalised by the dataset statistics. Feeding the raw
        tensors straight through would be a silent distribution error -- the
        model would run and return plausible actions, just wrong ones.

        So the RLinf form is only accepted when an observation bridge has been
        attached (`set_obs_bridge`); otherwise it raises rather than guessing.
        """
        if all(k in env_obs for k in ("instruction_bytes", "samples_dinov3", "state")):
            return self._unpack_packed(env_obs)
        if all(k in env_obs for k in ("instructions", "samples", "state")):
            return env_obs["instructions"], env_obs["samples"], env_obs["state"]
        if all(k in env_obs for k in self.RLINF_OBS_KEYS):
            if self._obs_bridge is None:
                raise RuntimeError(
                    "got RLinf-format env_obs but no observation bridge is "
                    "attached. Raw images and raw proprio are NOT what TurboVLA "
                    "consumes; call set_obs_bridge(make_obs_bridge(eval_policy)) "
                    "so preprocessing matches the SFT checkpoint exactly."
                )
            return self._obs_bridge(env_obs)
        raise KeyError(
            "env_obs matches neither form. Expected either "
            "(instructions, samples, state) or "
            f"{self.RLINF_OBS_KEYS}. Got {sorted(env_obs)}"
        )

    def set_obs_bridge(self, bridge) -> None:
        """Attach the RLinf-obs -> TurboVLA-inputs converter."""
        self._obs_bridge = bridge

    # ---- RLinf contract -----------------------------------------------------

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: Optional[Mapping[str, Any]] = None,
        calculate_logprobs: bool = True,
        calculate_values: bool = True,
        do_sample: bool = True,
        **kwargs,
    ):
        """Rollout step. Returns `(chunk_actions, result)`.

        `result["forward_inputs"]` carries `pre_tanh` -- the update pass needs
        the pre-squash draw, not the action.
        """
        if env_obs is None:
            raise ValueError("predict_action_batch needs env_obs")
        instructions, samples, state = self._unpack(env_obs)
        cond = self._condition(instructions, samples)
        deterministic = (not do_sample) and self.deterministic_eval
        # elementwise [B, horizon, action_dim]: RLinf's logprob_type does the
        # aggregation itself, and reshapes what we hand it
        action, pre_tanh, logprob, value = self.policy_head.act(
            cond, state, deterministic=deterministic, reduce=False
        )
        rollout_mu = None
        if ALIGNMENT_PROBE:
            rollout_mu = self.policy_head._trunk(cond, state)[0].detach().float()
        result = {
            "prev_logprobs": logprob if calculate_logprobs else None,
            "prev_values": (
                value if (calculate_values and value is not None)
                else torch.zeros(logprob.shape[0], device=logprob.device)
            ),
            # tensors only: RLinf splits every value along dim 0 to hand each
            # actor shard its slice, so a list or a nested dict raises there
            "forward_inputs": _pack_forward_inputs(
                instructions, samples, state, pre_tanh, rollout_mu),
        }
        return action, result

    def default_forward(
        self,
        forward_inputs: Optional[Mapping[str, Any]] = None,
        compute_logprobs: bool = False,
        compute_entropy: bool = False,
        compute_values: bool = False,
        **kwargs,
    ):
        """Update pass: re-score the stored sample under current parameters."""
        if forward_inputs is None:
            raise ValueError("default_forward needs forward_inputs")
        instructions, samples, state = self._unpack(forward_inputs)
        pre_tanh = forward_inputs.get("pre_tanh")
        if pre_tanh is None and (compute_logprobs or compute_entropy):
            raise KeyError(
                "forward_inputs has no 'pre_tanh'. It must be stored at rollout "
                "time: recovering it from the action needs atanh, which is lossy "
                "exactly where a trained policy lives."
            )
        if ALIGNMENT_PROBE and "tag_obs" in forward_inputs:
            got_obs = row_fingerprint(forward_inputs["samples_dinov3"])
            got_act = row_fingerprint(pre_tanh) if pre_tanh is not None else None
            want_obs = forward_inputs["tag_obs"].detach().double().cpu()
            want_act = forward_inputs["tag_act"].detach().double().cpu()
            # RELATIVE, with the fingerprint's own scale printed. An absolute
            # threshold here has no baseline: a random-projection fingerprint of
            # a 300k-element image has magnitude ~1e3, so |d|~1 is 0.1% -- that
            # is bf16 rounding, not a different row. Reporting a bare
            # "mismatch=1" against an invented tolerance is how a rounding
            # artefact gets read as a alignment bug.
            def _rel(got, want):
                scale = want.abs().clamp(min=1e-9)
                return float(((got - want).abs() / scale).max()), float(scale.max())

            r_obs, s_obs = _rel(got_obs, want_obs)
            r_act, s_act = (_rel(got_act, want_act) if got_act is not None
                            else (float("nan"), float("nan")))
            print(f"[align] rows={len(want_obs)} "
                  f"obs rel={r_obs:.3e} (|fp|={s_obs:.3e})  "
                  f"act rel={r_act:.3e} (|fp|={s_act:.3e})", flush=True)

            # Transport integrity is NOT content validity: a padded / all-zero
            # row travels intact and matches its own fingerprint. approx_kl=17
            # with ratio=0.99 can only happen if a FEW elements are catastrophic
            # while the rest are fine, so look for degenerate rows and outliers.
            img = forward_inputs["samples_dinov3"].detach().float()
            st_ = forward_inputs["state"].detach().float()
            pt = pre_tanh.detach().float() if pre_tanh is not None else None
            per_row_img = img.reshape(img.shape[0], -1).abs().mean(dim=1)
            per_row_st = st_.reshape(st_.shape[0], -1).abs().mean(dim=1)
            zero_img = int((per_row_img == 0).sum())
            zero_st = int((per_row_st == 0).sum())
            pt_max = float(pt.abs().max()) if pt is not None else float("nan")
            print(f"[align] |img| row-mean min={float(per_row_img.min()):.4f} "
                  f"max={float(per_row_img.max()):.4f} zero_rows={zero_img}  |  "
                  f"|state| min={float(per_row_st.min()):.4f} zero_rows={zero_st}  |  "
                  f"|pre_tanh| max={pt_max:.3f}", flush=True)

        cond = self._condition(instructions, samples)

        if ALIGNMENT_PROBE and "rollout_mu" in forward_inputs:
            with torch.no_grad():
                mu_now = self.policy_head._trunk(cond, state)[0].float()
            mu_then = forward_inputs["rollout_mu"].float()
            d = (mu_now - mu_then).abs()
            print(f"[align] Δmu vs rollout: mean={float(d.mean()):.4f} "
                  f"max={float(d.max()):.4f}  |mu_rollout| max={float(mu_then.abs().max()):.2f}",
                  flush=True)

        logprobs = entropy = values = None
        if compute_logprobs or compute_entropy:
            logprobs, entropy, values = self.policy_head.evaluate_actions(
                cond, state, pre_tanh=pre_tanh, reduce=False
            )
            if not compute_logprobs:
                logprobs = None
            if not compute_entropy:
                entropy = None
        if compute_values:
            if values is None:
                values = self.policy_head.value(cond, state)
        else:
            values = None
        return {"logprobs": logprobs, "entropy": entropy, "values": values}

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError(
                f"TurboVLA policy only implements DEFAULT, got {forward_type}"
            )
        return self.default_forward(**kwargs)

    # ---- parameter groups ---------------------------------------------------

    def rl_parameters(self):
        """Newly added tensors only (log_std, critic) -- usually a larger lr.

        Kept separate from the pretrained trunk on purpose: moving an SFT action
        head at a from-scratch learning rate is how the flow-matching line
        destroyed its head (`docs/12 §4`).
        """
        return self.policy_head.policy_parameters()

    def backbone_parameters(self):
        rl = {id(p) for p in self.rl_parameters()}
        return [p for p in self.parameters() if id(p) not in rl]


def build_from_cfg(cfg, torch_dtype=None):
    """RLinf `ModelBuilder`: (model_cfg, torch_dtype) -> policy.

    `get_model` hands over the `actor.model` slice. Construction is delegated to
    TurboVLA's own `TurboVLAPolicy` rather than rebuilt here, for two reasons:
    it is the path the SFT/eval numbers were produced on, and it carries the
    DINOv3 processor and proprio statistics that the observation bridge needs.
    A second construction path would be a second thing to keep in sync.
    """
    import inspect

    from turbovla.evaluation.policy import TurboVLAPolicy

    ckpt = cfg.get("ckpt_path", None)
    if not ckpt:
        raise ValueError("model cfg needs ckpt_path (the SFT checkpoint to start from)")
    accepted = set(inspect.signature(TurboVLAPolicy.__init__).parameters)
    kw = {k: cfg[k] for k in cfg.keys() if k in accepted and k != "self"}
    kw["ckpt_path"] = ckpt
    eval_policy = TurboVLAPolicy(**kw)

    policy = TurboVLAForRLActionPrediction(
        eval_policy.model,
        init_log_std=cfg.get("init_log_std", None),
        mean_clamp=cfg.get("mean_clamp", None),
        state_dependent_std=cfg.get("state_dependent_std", False),
        add_value_head=cfg.get("add_value_head", True),
    )
    # the bridge holds the SAME processor/statistics the checkpoint was trained
    # under; building a fresh one would silently shift the input distribution
    policy.set_obs_bridge(make_obs_bridge(eval_policy))
    if torch_dtype is not None:
        # Everything to one dtype, INCLUDING the critic and log_std.
        # A fp32 critic on a bf16 trunk is numerically nicer, but FSDP flattens
        # all parameters into one buffer and refuses a mixed-dtype flat param
        # ("Must flatten tensors with uniform dtype"). The distribution maths is
        # promoted to float32 inside the head regardless of parameter dtype, so
        # what is given up here is critic-weight precision, not log-prob
        # precision -- and RLinf's own fsdp_config runs its critic at the same
        # param_dtype.
        policy = policy.to(dtype=torch_dtype)
    return policy


def register_with_rlinf(model_type: str = "turbovla", force: bool = True) -> str:
    """Register TurboVLA through RLinf's public `register_model` API.

    Using the public registry rather than dropping files into
    `rlinf/models/embodiment/` means no fork to maintain: RLinf resolves
    `cfg.model_type == "turbovla"` to `build_from_cfg` at run time.
    """
    from rlinf.models import register_model

    register_model(model_type, build_from_cfg, category="embodied", force=force)
    return model_type


MAX_INSTRUCTION_BYTES = 256


def encode_instructions(instructions: Sequence[str]) -> torch.Tensor:
    """list[str] -> LongTensor [B, L], so instructions survive RLinf's transport.

    `huggingface_worker._split_policy_output` runs `torch.split(value, sizes,
    dim=0)` over EVERY value in `forward_inputs`; a `list[str]` raises
    `'list' object has no attribute 'split'`. RLinf's own adapters never hit
    this because they tokenize text during rollout and carry `input_ids`.

    TurboVLA's text encoder consumes raw strings and tokenises internally (with
    length-grouping), so rather than splitting that apart, the strings are
    carried as UTF-8 bytes and decoded back before the normal path runs. The
    differentiable graph is therefore untouched -- the update pass still runs
    text encoding, vision encoding and fusion, so gradients still reach the
    perception trunk. Only the transport changes.
    """
    rows = []
    for text in instructions:
        raw = text.encode("utf-8")
        if len(raw) > MAX_INSTRUCTION_BYTES:
            raise ValueError(
                f"instruction is {len(raw)} bytes, over MAX_INSTRUCTION_BYTES="
                f"{MAX_INSTRUCTION_BYTES}. Truncating would silently change the "
                f"task the policy is conditioned on: {text[:60]!r}..."
            )
        rows.append(list(raw) + [0] * (MAX_INSTRUCTION_BYTES - len(raw)))
    return torch.tensor(rows, dtype=torch.long)


def decode_instructions(tensor: torch.Tensor) -> list:
    """Inverse of `encode_instructions`. 0 is the pad byte (never valid UTF-8)."""
    out = []
    for row in tensor.detach().cpu().tolist():
        raw = bytes(b for b in row if b != 0)
        out.append(raw.decode("utf-8"))
    return out


def _to_hwc_uint8(image) -> "np.ndarray":
    """One frame from RLinf's env -> the HWC uint8 array TurboVLA's processor wants.

    RLinf stacks per-env frames as [H, W, C]; floats are assumed to be in [0, 1]
    (that is what `get_libero_image` produces after `to_tensor`). The assertion on
    channel position is deliberate: a silently transposed image still runs and
    still returns actions.
    """
    import numpy as np

    arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"expected a single [H,W,C] frame, got {arr.shape}")
    if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))          # CHW -> HWC
    if arr.shape[-1] not in (3, 4):
        raise ValueError(f"frame does not look like HWC RGB: {arr.shape}")
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


ALIGNMENT_PROBE = os.environ.get("TURBOVLA_ALIGNMENT_PROBE", "0") == "1"


def row_fingerprint(x: torch.Tensor) -> torch.Tensor:
    """(B,) deterministic fingerprint of each row, stable across dtype casts.

    A fixed random projection of the row, computed in float64 after rounding to
    ~fp16 resolution: transport may legitimately change dtype, and a fingerprint
    that trips on that would report misalignment where there is none.
    """
    flat = x.detach().reshape(x.shape[0], -1).float()
    flat = (flat * 1024.0).round() / 1024.0
    g = torch.Generator(device="cpu").manual_seed(20260810)
    w = torch.randn(flat.shape[1], generator=g, dtype=torch.float64)
    return (flat.double().cpu() * w).sum(dim=1)


def _pack_forward_inputs(instructions, samples, state, pre_tanh,
                         rollout_mu=None) -> dict:
    """Everything the update pass needs, as flat tensors keyed at the top level."""
    dinov3 = samples["dinov3"] if isinstance(samples, Mapping) else samples
    packed = {
        "instruction_bytes": encode_instructions(instructions).to(dinov3.device),
        "samples_dinov3": dinov3,
        "state": state,
        "pre_tanh": pre_tanh,
    }
    if ALIGNMENT_PROBE:
        # Carried alongside the data so the update pass can ask "is the row I am
        # scoring the row that produced this sample?". Two failures look the same
        # in approx_kl but are different bugs: the row's own tensors travelling
        # apart, versus the row travelling intact but paired with someone else's
        # old_logprob.
        packed["tag_obs"] = row_fingerprint(dinov3).to(dinov3.device)
        packed["tag_act"] = row_fingerprint(pre_tanh).to(dinov3.device)
        if rollout_mu is not None:
            # the mean AS THE ROLLOUT SAW IT. Inputs and transport have both been
            # cleared; if mu still differs at update time, the difference is in
            # the weights or the forward path (FSDP), not in the data.
            packed["rollout_mu"] = rollout_mu.to(dinov3.device)
    return packed


def make_obs_bridge(eval_policy):
    """RLinf env observation -> TurboVLA inputs, via TurboVLA's OWN preprocessing.

    Calls `TurboVLAPolicy._build_batch` / `_prepare_model_inputs` rather than
    reimplementing them. Reimplementation is the failure mode to avoid here: the
    DINOv3 processor's resize/normalise and the proprio statistics are part of
    what the SFT checkpoint was trained under, and a bridge that drifts from them
    produces a model that runs fine and is quietly wrong.
    """
    import numpy as np

    def bridge(env_obs):
        primary = [_to_hwc_uint8(x) for x in env_obs["main_images"]]
        wrist = [_to_hwc_uint8(x) for x in env_obs["wrist_images"]]
        states = [
            np.asarray(s.detach().cpu() if hasattr(s, "detach") else s, dtype=np.float32)
            for s in env_obs["states"]
        ]
        samples, state = eval_policy._build_batch(primary, wrist, states)
        samples, state = eval_policy._prepare_model_inputs(samples, state)
        return list(env_obs["task_descriptions"]), samples, state

    return bridge
