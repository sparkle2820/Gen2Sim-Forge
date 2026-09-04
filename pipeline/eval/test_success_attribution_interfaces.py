#!/usr/bin/env python3
"""CPU-only regression tests for success-attribution runner contracts."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

from flow_mjwarp_frozen_eval import (
    cpu_observation_tensors,
    flow_proprio_from_observation,
    paired_policy_latent,
    validate_gpu_rollout_contract,
)


class DummyPolicy:
    pred_horizon = 4
    action_dim = 7
    compute_dtype = torch.float32


def test_paired_latent_is_batch_order_invariant():
    policy = DummyPolicy()
    batch = paired_policy_latent(
        policy,
        seed=17,
        episode_indices=[3, 9],
        init_state_indices=[4, 2],
        chunk_index=5,
        torch_device=torch.device("cpu"),
    )
    sequential = torch.cat(
        [
            paired_policy_latent(
                policy,
                seed=17,
                episode_indices=[episode],
                init_state_indices=[init_state],
                chunk_index=5,
                torch_device=torch.device("cpu"),
            )
            for episode, init_state in ((3, 4), (9, 2))
        ],
        dim=0,
    )
    torch.testing.assert_close(batch, sequential, rtol=0, atol=0)
    changed_chunk = paired_policy_latent(
        policy,
        seed=17,
        episode_indices=[3, 9],
        init_state_indices=[4, 2],
        chunk_index=6,
        torch_device=torch.device("cpu"),
    )
    assert not torch.equal(batch, changed_chunk)


def test_cpu_observation_matches_upstream_layout():
    main = np.zeros((2, 3, 3), dtype=np.uint8)
    wrist = np.zeros((2, 3, 3), dtype=np.uint8)
    main[0, 0] = (10, 20, 30)
    wrist[0, 0] = (40, 50, 60)
    observation = {
        "agentview_image": main,
        "robot0_eye_in_hand_image": wrist,
        "robot0_eef_pos": np.asarray([1.0, 2.0, 3.0]),
        "robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.asarray([0.04, -0.04]),
    }
    state = flow_proprio_from_observation(observation)
    np.testing.assert_array_equal(
        state, np.asarray([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.04, -0.04])
    )
    main_t, wrist_t, state_t = cpu_observation_tensors(
        [observation], torch.device("cpu")
    )
    assert tuple(main_t.shape) == (1, 3, 2, 3)
    assert tuple(wrist_t.shape) == (1, 3, 2, 3)
    assert tuple(state_t.shape) == (1, 8)
    # Upstream rotates each CPU image by 180 degrees before the vision encoder.
    torch.testing.assert_close(
        main_t[0, :, -1, -1], torch.tensor([10, 20, 30]) / 255.0
    )
    torch.testing.assert_close(
        wrist_t[0, :, -1, -1], torch.tensor([40, 50, 60]) / 255.0
    )


def test_gpu_rollout_contract_rejects_cpu_runtime_paths():
    valid = SimpleNamespace(
        require_gpu_rollout_contract=True,
        physics_backend="mjwarp",
        controller="warp_torque_osc",
        observation_backend="mjwarp",
        device="cuda:0",
    )
    validate_gpu_rollout_contract(valid)
    for field, value in (
        ("physics_backend", "cpu"),
        ("controller", "robosuite_osc_pose"),
        ("observation_backend", "cpu_mujoco"),
        ("device", "cpu"),
    ):
        invalid = SimpleNamespace(**vars(valid))
        setattr(invalid, field, value)
        try:
            validate_gpu_rollout_contract(invalid)
        except ValueError as exc:
            assert "GPU rollout contract violation" in str(exc)
        else:
            raise AssertionError(f"contract accepted invalid {field}={value!r}")


def main():
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"  PASS  {test.__name__}")
    print(f"\n{len(tests)}/{len(tests)} passed")


if __name__ == "__main__":
    main()
