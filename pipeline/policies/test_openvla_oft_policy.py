"""Pin the pure preprocessing/postprocessing helpers in `openvla_oft_policy.py`
without needing the actual 7B checkpoint loaded (GPU-gated, matches every
other test in this directory that needs a real model on the training
machine).

Coverage here is deliberately narrow: `OpenVLAOFTPolicy.__init__` and
`predict_action_batch`'s model-calling path need the real checkpoint and a
GPU, so they are NOT covered by these tests -- only `_to_hwc_uint8` (a
static method, no model needed) and the gripper-action postprocessing this
module reuses from `experiments.robot.robot_utils` (imported directly, not
reimplemented -- see the module docstring's warning about
`rlinf_turbovla_policy.py`'s own `_to_env_action` history).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("draccus")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
try:
    import openvla_oft_policy as ovp
except ImportError:
    pytest.skip(
        "needs the vendored /root/openvla-oft checkout on OPENVLA_OFT_ROOT",
        allow_module_level=True,
    )


def test_to_hwc_uint8_passes_through_already_correct_shape():
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    out = ovp.OpenVLAOFTPolicy._to_hwc_uint8(img)
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8
    assert np.array_equal(out, img)


def test_to_hwc_uint8_drops_leading_batch_dim():
    img = (np.random.rand(1, 64, 64, 3) * 255).astype(np.uint8)
    out = ovp.OpenVLAOFTPolicy._to_hwc_uint8(img)
    assert out.shape == (64, 64, 3)


def test_to_hwc_uint8_transposes_chw_to_hwc():
    chw = (np.random.rand(3, 32, 48) * 255).astype(np.uint8)
    out = ovp.OpenVLAOFTPolicy._to_hwc_uint8(chw)
    assert out.shape == (32, 48, 3)


def test_to_hwc_uint8_rescales_float_0_1_range():
    img = np.full((8, 8, 3), 0.5, dtype=np.float32)
    out = ovp.OpenVLAOFTPolicy._to_hwc_uint8(img)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == 127 or out[0, 0, 0] == 128  # round of 0.5*255


def test_to_hwc_uint8_accepts_torch_tensor():
    import torch
    img = torch.zeros(3, 16, 16, dtype=torch.uint8)
    out = ovp.OpenVLAOFTPolicy._to_hwc_uint8(img)
    assert out.shape == (16, 16, 3)


def test_gripper_postprocessing_matches_run_libero_eval_openvla_convention():
    """The exact two-step postprocessing `run_libero_eval.py`'s
    `process_action` applies for model_family=="openvla": normalize [0,1] ->
    [-1,1], then invert the sign (OpenVLA's dataloader flips it vs. the
    LIBERO/robosuite convention). A raw action head output of gripper=1.0
    ("open" in the dataset's own [0,1] convention) must come out as -1.0
    (LIBERO's "open").
    """
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

    raw_open = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    a = normalize_gripper_action(raw_open, binarize=True)
    a = invert_gripper_action(a)
    assert a[6] == pytest.approx(-1.0)

    raw_close = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a = normalize_gripper_action(raw_close, binarize=True)
    a = invert_gripper_action(a)
    assert a[6] == pytest.approx(1.0)


def test_image_transform_has_no_default_and_rejects_silence():
    """The single most expensive bug this bridge can have.

    `rlinf_turbovla_policy.make_obs_bridge`'s docstring records the price of
    exactly this omission on the TurboVLA path: "this bridge originally
    applied nothing. Measured cost of that omission: 0/16 successes at 300
    steps with a checkpoint that scores ~90% CPU-strict on the same suite."
    This bridge shipped with the same omission and produced 0/20 on
    libero_10/t0 before it was caught. So: no default, and an unstated or
    unknown convention must raise rather than silently pick one.
    """
    cfg = ovp.OpenVLAOFTConfig(pretrained_checkpoint="/unused")
    assert cfg.image_transform == "", "image_transform must not acquire a default"

    import inspect
    sig = inspect.signature(ovp.build_from_cfg)
    p = sig.parameters["image_transform"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is inspect.Parameter.empty, "build_from_cfg must require it"


def test_config_defaults_match_official_libero_10_release_recipe():
    """Pins the specific values (not just that they exist) -- a silent
    default drift here (e.g. num_images_in_input back to 1, dropping the
    wrist camera) would run without error and just produce systematically
    wrong actions, the same shape of bug `rlinf_turbovla_policy.py`'s own
    history warns about.
    """
    cfg = ovp.OpenVLAOFTConfig(pretrained_checkpoint="/unused/for/this/test",
                               image_transform="mjwarp_hflip")
    assert cfg.unnorm_key == "libero_10_no_noops"
    assert cfg.model_family == "openvla"
    assert cfg.use_l1_regression is True
    assert cfg.use_diffusion is False
    assert cfg.num_images_in_input == 2
    assert cfg.use_proprio is True
    assert cfg.center_crop is True
