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

import math
import os
import sys
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import nn

# 走到名为 `pipeline` 的那一层再插入，不数 dirname 层数——这些文件在 2026-09-04
# 的拆分里从 pipeline/ 下一层挪到了两层，写死的两层 dirname 就落在了
# pipeline/legacy/ 上，_modpath 从此找不到。
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)

from _modpath import setup as _modpath_setup; _modpath_setup()
from turbovla_stochastic_head import (  # noqa: E402
    TurboVLAStochasticHead,
    trunk_forward,
)
from turbovla_residual_actor import (  # noqa: E402
    ResidualActorCritic,
    freeze_module,
)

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


class _RLinfPolicyCommon:
    """Everything both RL adapters share: observation handling and `forward`.

    A mixin rather than per-method aliases on the second class. Aliasing is
    silently incomplete the moment one helper calls another, and it was: the
    first version aliased `_unpack` without `_unpack_packed` (fails only on the
    update path) and then omitted `forward` entirely, which surfaces as
    `_forward_unimplemented() got an unexpected keyword argument
    'forward_inputs'` from inside FSDP -- three layers below the omission.
    """

    @property
    def _n_motion(self) -> int:
        """Motion dims = everything but the gripper."""
        return self.action_dim - 1

    def _to_env_action(self, action: torch.Tensor) -> torch.Tensor:
        """Normalized -> env action, vectorised.

        Mirrors `turbovla.evaluation.policy.normalized_action_to_env_action`:
        the arm dims get the affine map onto [ACTION_MIN, ACTION_MAX] and the
        gripper is thresholded to +/-1. Our Bernoulli head already emits +/-1,
        so `gripper_command_from_norm` is the identity on it -- asserted in
        `test_env_action_matches_turbovla_row_by_row` against the real function
        rather than assumed.
        """
        lo, hi = self._action_bounds(action.device, action.dtype)
        arm = 0.5 * (action[..., :self._n_motion] + 1.0) * (hi - lo) + lo
        grip = torch.where(action[..., self._n_motion:] > 0, 1.0, -1.0)
        return torch.cat([arm, grip.to(arm.dtype)], dim=-1)

    def _action_bounds(self, device, dtype):
        if getattr(self, "_bounds_cache", None) is None:
            from turbovla.evaluation.policy import ACTION_MAX, ACTION_MIN

            n = self._n_motion
            self._bounds_cache = (
                torch.as_tensor(ACTION_MIN[:n]).to(device=device, dtype=dtype),
                torch.as_tensor(ACTION_MAX[:n]).to(device=device, dtype=dtype),
            )
        return self._bounds_cache

    def set_motion_identity_gate(self, gate):
        """Install a deterministic language -> identity-mask callable.

        The callable receives ``(instructions, device=...)`` and returns a bool
        tensor shaped ``[batch]``.  The policy owns this seam because it still
        owns the language strings; the action head only sees fused features.
        Rollout and update both call it, so PPO re-scores the same distribution.
        """
        if gate is not None and not callable(gate):
            raise TypeError("motion identity gate must be callable or None")
        self._motion_identity_gate_fn = gate
        return self

    def _motion_identity_mask(self, instructions, device):
        gate = getattr(self, "_motion_identity_gate_fn", None)
        if gate is None:
            return None
        mask = torch.as_tensor(
            gate(instructions, device=device), device=device, dtype=torch.bool
        )
        expected = (len(instructions),)
        if tuple(mask.shape) != expected:
            raise ValueError(
                f"motion identity gate returned {tuple(mask.shape)}, "
                f"expected {expected}"
            )
        return mask

    def default_forward(self, forward_inputs=None, compute_logprobs: bool = False,
                        compute_entropy: bool = False,
                        compute_values: bool = False, **kwargs):
        """Update pass: re-score the stored draw under the current residual."""
        if forward_inputs is None:
            raise ValueError("default_forward needs forward_inputs")
        instructions, samples, state = self._unpack(forward_inputs)
        pre_tanh = forward_inputs.get("pre_tanh")
        gripper = forward_inputs.get("gripper")
        if (pre_tanh is None or gripper is None) and (compute_logprobs or compute_entropy):
            missing = "pre_tanh" if pre_tanh is None else "gripper"
            raise KeyError(
                f"forward_inputs has no {missing!r}. Both are stored at rollout "
                f"time: pre_tanh because atanh is lossy where a trained policy "
                f"lives, gripper because a Bernoulli draw cannot be read back "
                f"off a squashed action at all."
            )
        cond = self._condition(instructions, samples)
        u_ref, feats = self._reference(cond, state)
        motion_identity_mask = self._motion_identity_mask(
            instructions, device=u_ref.device
        )

        out = {}
        if compute_logprobs or compute_entropy:
            # `action` is only read for its gripper column, so the motion
            # columns are filled from the stored draw rather than recomputed.
            action = torch.cat([torch.tanh(pre_tanh), gripper.unsqueeze(-1)], dim=-1)
            logprob, value = self.actor.evaluate_actions(
                feats, None, action, pre_tanh, reduce=False, u_ref=u_ref,
                value_features=feats.mean(dim=-2),
                motion_identity_mask=motion_identity_mask)
            value = value.unsqueeze(-1)
            if compute_logprobs:
                out["logprobs"] = logprob
            if compute_entropy:
                # Gaussian entropy on the motion dims only, and WITHOUT the tanh
                # Jacobian -- it overstates entropy as actions saturate. Named
                # so nobody wires it into a bonus thinking it is exact.
                out["entropy"] = (self.actor.log_std
                                  + 0.5 * math.log(2 * math.pi * math.e)).sum()
        if compute_values:
            out["values"] = self.actor.value(feats.mean(dim=-2)).unsqueeze(-1)
        return out

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError(
                f"TurboVLA policy only implements DEFAULT, got {forward_type}"
            )
        return self.default_forward(**kwargs)

    PACKED_KEYS = ("instruction_bytes", "samples_dinov3", "state", "pre_tanh")
    RLINF_OBS_KEYS = ("main_images", "wrist_images", "states", "task_descriptions")

    def _condition(self, instructions: Sequence[str], samples) -> torch.Tensor:
        """The tokens the SFT head consumed."""
        cond = self.model.encode_condition(instructions, samples)
        dtype = self.model.action_head.decoder.action_queries.weight.dtype
        return cond.to(dtype=dtype)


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
        # `sorted(env_obs)` on a non-mapping raises TypeError from inside the
        # error path, hiding the actual problem. `chunk_step` returns a LIST of
        # per-step observations, and passing that straight back is the natural
        # mistake -- the message should say so.
        if not isinstance(env_obs, Mapping):
            raise TypeError(
                f"env_obs must be a mapping, got {type(env_obs).__name__}. "
                f"`chunk_step` returns (obs_list, ...) -- pass `obs_list[-1]`."
            )
        raise KeyError(
            "env_obs matches neither form. Expected either "
            "(instructions, samples, state) or "
            f"{self.RLINF_OBS_KEYS}. Got {sorted(env_obs)}"
        )

    def set_obs_bridge(self, bridge) -> None:
        """Attach the RLinf-obs -> TurboVLA-inputs converter."""
        self._obs_bridge = bridge


class TurboVLAForRLActionPrediction(_RLinfPolicyCommon, nn.Module, BasePolicy):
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
        # ★ Normalized -> env action. This adapter shipped WITHOUT it while the
        # residual one had it: the two drifted, and the full path emitted
        # normalized [-1,1] values to an env expecting
        # [ACTION_MIN, ACTION_MAX]. It scored 0/32 on libero_10 [2,3,8,9] where
        # the same checkpoint reaches ~51% through the residual adapter.
        #
        # Neither the shape tests nor the two-axis code review caught it -- only
        # running an experiment through this path did. Hence: the conversion
        # lives on the shared mixin now, not on one class.
        env_action = self._to_env_action(action)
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
                instructions, samples, state, pre_tanh, rollout_mu,
                training_task_slot=env_obs.get("training_task_slot")),
        }
        return env_action, result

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


class FrozenBertPrototypeIdentityGate:
    """Classify instructions from frozen BERT features, without task ids.

    The gate may only choose whether the motion residual is exactly zero.  It
    never selects an action or a task-specific residual, which keeps the
    policy's runtime input contract at ``(images, proprioception, language)``.
    """

    def __init__(self, text_encoder, payload: Mapping[str, Any]) -> None:
        if payload.get("kind") != "frozen_bert_nearest_prototype":
            raise ValueError(
                f"unsupported language gate: {payload.get('kind')!r}"
            )
        if payload.get("runtime_inputs") != "language_strings_only":
            raise ValueError("language gate is not certified language-only")
        labels = [int(label) for label in payload.get("labels", ())]
        prototypes = torch.as_tensor(payload.get("prototypes")).float()
        if prototypes.ndim != 2 or prototypes.shape[0] != len(labels):
            raise ValueError(
                "language gate prototypes must be [labels, hidden], got "
                f"{tuple(prototypes.shape)} for {len(labels)} labels"
            )
        identity_labels = frozenset(
            int(label) for label in payload.get("identity_labels", ())
        )
        if not identity_labels or not identity_labels.issubset(labels):
            raise ValueError("language gate identity labels are not in labels")
        min_margin = float(payload.get("prototype_min_margin", 0.0))
        if not math.isfinite(min_margin) or min_margin <= 0.0:
            raise ValueError("language gate prototype margin must be finite and > 0")

        self.text_encoder = text_encoder
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.identity_labels = identity_labels
        self.prototypes = torch.nn.functional.normalize(prototypes, dim=-1)
        self.required_margin = 0.5 * min_margin
        self.cache = {}
        self.runtime_labels = {}
        self.runtime_margins = {}

    @torch.inference_mode()
    def _classify(self, instructions, device):
        hidden, token_mask, _ = self.text_encoder.encode_bert_hidden(
            instructions, device=device
        )
        weight = token_mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden.float() * weight).sum(1) / weight.sum(1).clamp_min(1.0)
        embeddings = torch.nn.functional.normalize(pooled, dim=-1)
        similarities = embeddings @ self.prototypes.to(device).T
        if similarities.shape[1] < 2:
            raise ValueError("language gate needs at least two prototypes")
        top = similarities.topk(k=2, dim=1)
        margin = top.values[:, 0] - top.values[:, 1]
        if not bool((margin >= self.required_margin).all()):
            raise ValueError(
                "language gate confidence below certified margin: "
                f"got {margin.cpu().tolist()}, required {self.required_margin}"
            )
        labels = self.labels.to(device)[top.indices[:, 0]]
        return labels.cpu().tolist(), margin.cpu().tolist()

    def __call__(self, instructions, *, device):
        normalized = [str(text) for text in instructions]
        missing = list(
            dict.fromkeys(text for text in normalized if text not in self.cache)
        )
        if missing:
            labels, margins = self._classify(missing, device)
            for text, label, margin in zip(missing, labels, margins):
                self.cache[text] = int(label) in self.identity_labels
                self.runtime_labels[text] = int(label)
                self.runtime_margins[text] = float(margin)
        return torch.tensor(
            [self.cache[text] for text in normalized],
            dtype=torch.bool,
            device=device,
        )


def load_residual_initialization(
    policy, checkpoint, *, expected_base_checkpoint: str
):
    """Load a certified residual initialization without partial mutation.

    All metadata, keys, shapes and the raw-gripper identity row are checked
    before the first tensor is copied into ``policy``.  This prevents a wrong
    checkpoint from leaving a half-loaded actor after ``load_state_dict``
    raises.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    schema = payload.get("schema")
    allowed = {
        "t2389-routed-residual-v1",
        "t2389-routed-residual-language-gate-v1",
    }
    if schema not in allowed:
        raise ValueError(f"unsupported residual initialization schema: {schema!r}")
    if payload.get("runtime_task_ids") is not False:
        raise ValueError("residual initialization is not task-id-free")
    if payload.get("gripper") != "raw_identity":
        raise ValueError("residual initialization does not preserve raw gripper")
    got_base = os.path.normpath(str(payload.get("base_checkpoint", "")))
    want_base = os.path.normpath(str(expected_base_checkpoint))
    if got_base != want_base:
        raise ValueError(
            f"residual base checkpoint {got_base!r} != configured base "
            f"checkpoint {want_base!r}"
        )
    if float(payload.get("residual_scale", math.nan)) != float(
        policy.actor.residual_scale
    ):
        raise ValueError("residual scale does not match the configured actor")
    expected_hidden = policy.actor.residual_net[0].out_features
    if int(payload.get("hidden", -1)) != expected_hidden:
        raise ValueError("residual hidden size does not match the configured actor")

    candidate = payload.get("residual_state_dict")
    if not isinstance(candidate, Mapping):
        raise ValueError("residual checkpoint has no residual_state_dict mapping")
    current = policy.actor.residual_net.state_dict()
    if set(candidate) != set(current):
        missing = sorted(set(current) - set(candidate))
        extra = sorted(set(candidate) - set(current))
        raise ValueError(
            f"residual state keys mismatch: missing={missing}, extra={extra}"
        )
    for key, expected in current.items():
        value = candidate[key]
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(expected.shape):
            shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
            raise ValueError(
                f"residual state shape mismatch for {key}: {shape} != "
                f"{tuple(expected.shape)}"
            )

    final_name, _ = list(policy.actor.residual_net.named_children())[-1]
    gripper_weight = candidate[f"{final_name}.weight"][-1]
    gripper_bias = candidate[f"{final_name}.bias"][-1]
    if not torch.equal(gripper_weight, torch.zeros_like(gripper_weight)) or not torch.equal(
        gripper_bias, torch.zeros_like(gripper_bias)
    ):
        raise ValueError("residual initialization changes the raw gripper row")

    gate = None
    if schema == "t2389-routed-residual-language-gate-v1":
        text_encoder = getattr(policy.model, "text_encoder", None)
        if text_encoder is None:
            raise ValueError("language-gated residual needs model.text_encoder")
        gate = FrozenBertPrototypeIdentityGate(
            text_encoder, payload.get("language_identity_gate", {})
        )

    policy.actor.residual_net.load_state_dict(candidate, strict=True)
    policy.set_motion_identity_gate(gate)
    policy._residual_init_checkpoint = str(checkpoint)
    policy._residual_init_schema = schema
    return policy

def build_from_cfg(cfg, torch_dtype=None):
    """RLinf `ModelBuilder`: (model_cfg, torch_dtype) -> policy.

    `get_model` hands over the `actor.model` slice. Construction is delegated to
    TurboVLA's own `TurboVLAPolicy` rather than rebuilt here, for two reasons:
    it is the path the SFT/eval numbers were produced on, and it carries the
    DINOv3 processor and proprio statistics that the observation bridge needs.
    A second construction path would be a second thing to keep in sync.
    """
    import inspect

    # Validated BEFORE anything is constructed: a typo here should not cost a
    # checkpoint load first. `policy_kind` selects which step of the route's §4
    # sequence to build; the default is the residual BASELINE, not the full
    # unlock, because the route puts "先冻结大 VLA, 训练 compact residual actor
    # + twin critic" first and the deeper unlocking after it -- so what you get
    # by forgetting a flag should be the earlier, cheaper-to-be-wrong step.
    kind = str(cfg.get("policy_kind", "residual")).lower()
    if kind not in ("residual", "full"):
        raise ValueError(
            f"policy_kind={kind!r}; expected 'residual' (route §4 baseline: "
            f"frozen VLA + bounded residual + twin critic) or 'full' "
            f"(the deeper unlock, which the route places after that baseline)"
        )
    residual_init_checkpoint = cfg.get("residual_init_checkpoint", None)
    if residual_init_checkpoint and kind != "residual":
        raise ValueError(
            "residual_init_checkpoint requires policy_kind='residual'"
        )

    from turbovla.evaluation.policy import TurboVLAPolicy

    ckpt = cfg.get("ckpt_path", None)
    if not ckpt:
        raise ValueError("model cfg needs ckpt_path (the SFT checkpoint to start from)")
    accepted = set(inspect.signature(TurboVLAPolicy.__init__).parameters)
    kw = {k: cfg[k] for k in cfg.keys() if k in accepted and k != "self"}
    kw["ckpt_path"] = ckpt
    eval_policy = TurboVLAPolicy(**kw)

    if kind == "residual":
        policy = TurboVLAResidualForRL(
            eval_policy.model,
            residual_scale=cfg.get("residual_scale", 0.3),
            init_log_std=cfg.get("init_log_std", -1.0),
            hidden=cfg.get("residual_hidden", 256),
            twin_critic=cfg.get("twin_critic", True),
            squash=cfg.get("squash_actions", True),
        )
    elif kind == "full":
        policy = TurboVLAForRLActionPrediction(
            eval_policy.model,
            init_log_std=cfg.get("init_log_std", None),
            mean_clamp=cfg.get("mean_clamp", None),
            state_dependent_std=cfg.get("state_dependent_std", False),
            add_value_head=cfg.get("add_value_head", True),
        )
    else:                                    # unreachable: validated above
        raise AssertionError(kind)
    if residual_init_checkpoint:
        load_residual_initialization(
            policy,
            residual_init_checkpoint,
            expected_base_checkpoint=ckpt,
        )
    # the bridge holds the SAME processor/statistics the checkpoint was trained
    # under; building a fresh one would silently shift the input distribution
    policy.set_obs_bridge(make_obs_bridge(
        eval_policy, image_transform=cfg.get("image_transform", "mjwarp_hflip")))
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
                         rollout_mu=None, gripper=None,
                         training_task_slot=None) -> dict:
    """Everything the update pass needs, as flat tensors keyed at the top level.

    `gripper` is only set by the residual policy, whose last dim is a Bernoulli
    draw rather than a squashed Gaussian: `pre_tanh` covers the 6 motion dims
    and says nothing about which of +/-1 was sampled. Leaving it out would make
    the update pass re-score a coin flip it never saw -- a wrong ratio on
    exactly the dimension that decides when the gripper closes.
    """
    dinov3 = samples["dinov3"] if isinstance(samples, Mapping) else samples
    packed = {
        "instruction_bytes": encode_instructions(instructions).to(dinov3.device),
        "samples_dinov3": dinov3,
        "state": state,
        "pre_tanh": pre_tanh,
    }
    if gripper is not None:
        packed["gripper"] = gripper
    if training_task_slot is not None:
        slot = torch.as_tensor(training_task_slot, device=dinov3.device)
        if slot.ndim != 1 or slot.shape[0] != dinov3.shape[0]:
            raise ValueError(
                "training_task_slot must be [batch], got "
                f"{tuple(slot.shape)} for batch={dinov3.shape[0]}"
            )
        packed["training_task_slot"] = slot.to(torch.long)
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



class TurboVLAResidualForRL(_RLinfPolicyCommon, nn.Module, BasePolicy):
    """The route's step one: a FROZEN TurboVLA plus a compact residual actor.

    Differs from `TurboVLAForRLActionPrediction` in exactly the ways
    `tasks.pdf` §4 sequences: the big VLA does not move, the policy is a bounded
    residual in pre-squash space, and there are twin critics. That module stays
    for the "更深解锁" step which the route places after a passing baseline.

    ★ `u_ref` comes from the head's own pre-tanh `mean`, not from `atanh(action)`.
    They are equal by construction (the SFT action is `tanh(mean)`), so the
    round trip buys nothing and loses precision exactly where the policy
    saturates -- and on the gripper, where `|a| == 1` for 100% of the corpus,
    `atanh` is not even defined.
    """

    def __init__(self, model: nn.Module, residual_scale: float = 0.3,
                 init_log_std: float = -1.0, hidden: int = 256,
                 twin_critic: bool = True, squash: bool = True,
                 deterministic_eval: bool = True) -> None:
        super().__init__()
        head = getattr(model, "action_head", None)
        if head is None:
            raise AttributeError("model has no .action_head; expected a TurboVLA")
        decoder = head.decoder
        hidden_dim = decoder.action_queries.weight.shape[1]
        horizon = decoder.action_queries.weight.shape[0]
        action_dim = decoder.action_projection.layers[-1].out_features

        # Assert on the COUNT: a wrong module path freezes nothing, and the run
        # then looks completely normal until the reference starts drifting --
        # at which point the residual is no longer a residual on anything fixed.
        n_frozen = freeze_module(model)
        if n_frozen == 0:
            raise RuntimeError(
                "freeze_module froze 0 tensors; the backbone would train. This "
                "is the one thing the residual baseline is defined by."
            )
        self.n_frozen = n_frozen

        self.model = model
        self.det_head = head
        self.actor = ResidualActorCritic(
            feature_dim=hidden_dim, action_dim=action_dim,
            n_motion=action_dim - 1, residual_scale=residual_scale,
            init_log_std=init_log_std, hidden=hidden, twin_critic=twin_critic,
            squash=squash,
        )
        self.action_dim = action_dim
        self.num_action_chunks = horizon
        self.deterministic_eval = bool(deterministic_eval)
        self._obs_bridge = None

    def train(self, mode: bool = True):
        """Keep the frozen trunk in eval whatever the trainer does to us.

        `freeze_module` does call `.eval()`, but the two halves of "frozen" do
        not have the same durability: `requires_grad_(False)` is state on the
        parameters and survives, while `.eval()` is a flag any later
        `.train()` walks straight over. Both FSDP actor workers open every
        training round with `self.model.train()`, which is *this* module, so
        the backbone came back to life on the update pass.

        Measured cost of not doing this (single obs, identical inputs):

            eval  vs eval    0.000e+00     control -- kernels are deterministic
            train vs train   1.43          14 dropout layers resampling
            eval  vs train   mean 0.110    on |cond| mean 0.557  = ~20%

        Rollout samples in eval and records `prev_logprobs`; the update pass
        re-scored the same `pre_tanh` against a condition perturbed by 20%. So
        the PPO ratio was never 1 even before the first optimizer step:
        `approx_kl` 0.966 at step 0, mean ratio 0.81, 42% of samples clipped,
        and success flat across 40 steps.

        TurboVLA already does exactly this for the frozen BERT
        (`TextEncoder.train` forces `self.bert.eval()`), which is why the text
        half looked fine and the other 14 -- `vision_projection` and the
        action-head decoder -- did not.
        """
        super().train(mode)
        self.model.eval()
        return self

    def _reference(self, cond: torch.Tensor, state: torch.Tensor):
        """`(a_ref, features)` from the frozen trunk. No grad ever flows here.

        ★ Returns the PRE-TANH value, which is what `u_ref` wants.
        `ACTDecoder.forward` ends with `torch.tanh(self.action_projection(h))`,
        so the SFT action is `tanh(mean)` and `u_ref == mean` exactly -- no
        atanh round trip, and nothing to clamp.

        ⚠️ Read `ACTDecoder.forward`, not just `TurboVLAActionHead.forward`.
        The head is `return self.decoder(cat(tokens, state_tokens))`, which
        looks like it applies no squashing; the tanh is one level down. I
        concluded "no tanh" from the head alone, switched the actor to
        `squash=False`, and then "confirmed" it by comparing this pre-tanh value
        against `predict_normalized`'s post-tanh output -- two quantities that
        SHOULD differ. `tanh(-9.375) = -1.0` and `tanh(0.8945) = 0.7136` are
        exactly the numbers the official path reported.
        """
        with torch.no_grad():
            mean, hidden = trunk_forward(self.det_head, cond, state)
        # Left in the trunk's dtype on purpose: FSDP casts the residual net to
        # the same dtype, and forcing fp32 here gives
        # `mat1 and mat2 must have the same dtype`. `ResidualActorCritic`
        # returns fp32 from its heads, so the distribution maths is still fp32.
        return mean, hidden

    # RLinf stacks per-step values into `[num_chunk+1, bsz, chunk_size]` and
    # then `transpose(1, 2).reshape((num_chunk+1) * chunk_size, bsz)`
    # (`algorithms/utils.py:116`). With `logprob_type: chunk_level` that
    # chunk_size is 1, so each call must return `[bsz, 1]`:
    #   per-slot `[bsz, horizon]` -> "shape '[19, 2]' invalid for input of 456"
    #   squeezed  `[bsz]`         -> "Dimension out of range ... but got 2"
    # Neither message mentions the critic or the horizon.
    def predict_action_batch(self, env_obs=None, calculate_logprobs: bool = True,
                             calculate_values: bool = True,
                             do_sample: bool = True, **kwargs):
        if env_obs is None:
            raise ValueError("predict_action_batch needs env_obs")
        instructions, samples, state = self._unpack(env_obs)
        cond = self._condition(instructions, samples)
        u_ref, feats = self._reference(cond, state)
        motion_identity_mask = self._motion_identity_mask(
            instructions, device=u_ref.device
        )
        deterministic = (not do_sample) and self.deterministic_eval
        action, pre_tanh, logprob, value = self.actor.act(
            feats, u_ref=u_ref, deterministic=deterministic, reduce=False,
            value_features=feats.mean(dim=-2),
            motion_identity_mask=motion_identity_mask,
        )
        value = value.unsqueeze(-1)
        # ★ The policy lives in NORMALIZED action space; the env does not.
        # `TurboVLABatchPolicy.act` ends with `normalized_action_to_env_action`
        # and this adapter originally skipped it, handing raw [-1,1] values to
        # an env expecting [ACTION_MIN, ACTION_MAX]. Measured cost: 0/16
        # successes at 300 steps from a checkpoint that scores ~90% CPU-strict.
        # Keep `pre_tanh` and `logprob` in normalized space -- that is where the
        # distribution is defined and where the update pass re-scores.
        env_action = self._to_env_action(action)
        result = {
            "prev_logprobs": logprob if calculate_logprobs else None,
            "prev_values": value if calculate_values else torch.zeros_like(value),
            "forward_inputs": _pack_forward_inputs(
                instructions, samples, state, pre_tanh, None,
                gripper=action[..., self.actor.n_motion].detach(),
                training_task_slot=env_obs.get("training_task_slot")),
        }
        return env_action, result

    def policy_parameters(self):
        return self.actor.policy_parameters()

    def optimizer_parameter_roles(self) -> dict[str, tuple[str, ...]]:
        """Explicit optimizer roles in this policy's ``named_parameters`` space."""
        roles = self.actor.optimizer_parameter_roles()
        prefixed = {
            role: tuple(f"actor.{name}" for name in names)
            for role, names in roles.items()
        }
        trainable = {
            name for name, param in self.named_parameters() if param.requires_grad
        }
        covered = set(prefixed["actor"]) | set(prefixed["critic"])
        if covered != trainable or set(prefixed["actor"]) & set(prefixed["critic"]):
            raise RuntimeError(
                "policy optimizer roles do not cover trainable parameters exactly"
            )
        return prefixed

    # RLinf asks for `rl_parameters`; for the residual baseline every trainable
    # tensor IS new, so the two lists coincide.
    rl_parameters = policy_parameters


def make_obs_bridge(eval_policy, *, image_transform: str):
    """RLinf env observation -> TurboVLA inputs, via TurboVLA's OWN preprocessing.

    Calls `TurboVLAPolicy._build_batch` / `_prepare_model_inputs` rather than
    reimplementing them. Reimplementation is the failure mode to avoid here: the
    DINOv3 processor's resize/normalise and the proprio statistics are part of
    what the SFT checkpoint was trained under, and a bridge that drifts from them
    produces a model that runs fine and is quietly wrong.

    ★ `image_transform` is NOT optional in practice. MJWarp's renderer and
    LIBERO's differ in orientation; the validated batch path defaults to
    `mjwarp_hflip` and this bridge originally applied nothing. Measured cost of
    that omission: **0/16 successes at 300 steps** with a checkpoint that scores
    ~90% CPU-strict on the same suite. The transform table's own comment says
    it exists "so a caller states the convention instead of inheriting whatever
    happened to work once" -- and inheriting silence is exactly what happened.
    A default would just move the silence one level up: the caller who feeds CPU
    frames would inherit the MJWarp convention without noticing.

    📌 The failure is exactly the one `build_mjwarp_demo_dataset.py` warns about
    for the dataset: wrong orientation leaves "plausible actions, every episode
    failing". It says nothing in the logs.
    """
    import numpy as np

    from turbovla_batch_policy import IMAGE_TRANSFORMS

    if image_transform not in IMAGE_TRANSFORMS:
        raise ValueError(
            f"unknown image_transform {image_transform!r}; "
            f"choose from {sorted(IMAGE_TRANSFORMS)}"
        )
    xform = IMAGE_TRANSFORMS[image_transform]

    def _batch_xform(frames):
        """The table's transforms take a batched `(N, H, W, 3)` array."""
        arr = np.stack(frames)
        return list(np.ascontiguousarray(xform(arr)))

    def bridge(env_obs):
        primary = _batch_xform([_to_hwc_uint8(x) for x in env_obs["main_images"]])
        wrist = _batch_xform([_to_hwc_uint8(x) for x in env_obs["wrist_images"]])
        states = [
            np.asarray(s.detach().cpu() if hasattr(s, "detach") else s, dtype=np.float32)
            for s in env_obs["states"]
        ]
        samples, state = eval_policy._build_batch(primary, wrist, states)
        samples, state = eval_policy._prepare_model_inputs(samples, state)
        return list(env_obs["task_descriptions"]), samples, state

    return bridge
