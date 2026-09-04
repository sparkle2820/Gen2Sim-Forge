#!/usr/bin/env python3
"""Run this FIRST. It measures physics and behaviour, not shapes.

    python check_pipeline_health.py --ckpt <turbovla.pth> --dinov3 <dir> --bert <dir>
    python check_pipeline_health.py --physics-only        # no checkpoint needed

## Why this exists

Every contract test in this repo passed while the arm had 1/100 of its authority
and every rollout scored 0/16. They assert shapes, keys, and that actions reach
the right world block. None of them asserted that a commanded motion of a given
size actually happens, so a `WarpVecEnv` built with the default `substeps=1` --
one 2 ms physics step per 50 ms control interval -- looked completely healthy.

Four separate misconfigurations were found in one session, and all four produced
the SAME symptom: a policy that behaves plausibly and never succeeds.

    substeps not passed          14 mm of travel on a full-scale command
    image transform not applied  the model sees mirrored frames
    de-normalisation skipped     actions in the wrong space
    gripper not a residual       gripper inverted, arm correct to 1e-3

None raised. None was visible in a loss curve. The checks below would each have
caught one in seconds, which is why they are the entry point rather than an
afterthought.

## The numbers are recorded, not invented

Each check prints REF (what this pipeline measured when known-good) next to GOT.
A threshold with no recorded reference is just a number someone liked.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
# Measured on this pipeline, 2026-08-11, RTX 3090 / mujoco-warp 3.10.0.2.
REF = {
    "arm_authority_m": (0.44, 0.30),      # (measured good, minimum to pass)
    "arm_authority_broken_m": 0.014,      # what substeps=1 produced
    "success_16": (15, 13),               # (measured good, minimum to pass)
}


def _ok(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def check_arm_authority(suite: str = "libero_spatial", task_id: int = 0) -> bool:
    """A full-scale +x command, held for 48 control steps, must move the arm.

    This is the check that separates "the controller is misconfigured" from
    "the policy is bad", and it needs no checkpoint. With `substeps=1` the
    end effector travelled 0.014 m; with the correct 25 it travels 0.44 m.
    Nothing else in the suite distinguishes those two worlds.
    """
    from mjwarp_libero_env import MJWarpLiberoEnv

    class _Cfg(dict):
        __getattr__ = dict.get

    cfg = _Cfg(task_suite_name=suite, max_episode_steps=300, auto_reset=False,
               ignore_terminations=False, seed=0, group_size=1,
               init_params={"camera_heights": 128, "camera_widths": 128})
    env = MJWarpLiberoEnv(cfg=cfg, num_envs=2, task_ids=[task_id])
    try:
        obs, _ = env.reset(randomize=False)
        start = obs["states"][0, :3].clone()
        actions = torch.zeros(2, 12, 7)
        actions[:, :, 0] = 1.0
        actions[:, :, 6] = -1.0
        for _ in range(4):                      # 48 control steps
            obs_list, *_ = env.chunk_step(actions)
        travel = float((obs_list[-1]["states"][0, :3] - start).norm())
    finally:
        env.close()

    good, floor = REF["arm_authority_m"]
    passed = travel >= floor
    print(f"  [{_ok(passed)}] arm authority   GOT {travel:.3f} m   "
          f"REF {good:.3f} m   min {floor:.2f} m   "
          f"(substeps=1 gave {REF['arm_authority_broken_m']:.3f})")
    if not passed:
        print("         -> check `substeps` (must be 25 at 20 Hz / 0.002 s) and "
              "that the controller is WarpTorqueOSC on step_with_split_controller")
    return passed


def check_reference_success(ckpt: str, dinov3: str, bert: str,
                            n_envs: int = 16, steps: int = 300) -> bool:
    """The frozen policy, greedy, must reproduce its known success rate.

    Catches everything downstream of physics: image convention, proprio
    normalisation, action de-normalisation, gripper convention. Each of those
    failed independently during development and each produced 0/16.
    """
    import yaml  # noqa: F401  (kept so the import error is early and clear)

    from mjwarp_libero_env import MJWarpLiberoEnv
    import rlinf_turbovla_policy as tv

    class _Cfg(dict):
        __getattr__ = dict.get

    policy = tv.build_from_cfg(_Cfg(ckpt_path=ckpt, dinov3_path=dinov3,
                                    bert_path=bert, precision="bf16"))
    policy = policy.cuda().eval()
    cfg = _Cfg(task_suite_name="libero_spatial", max_episode_steps=steps,
               auto_reset=False, ignore_terminations=False, seed=0, group_size=1,
               init_params={"camera_heights": 256, "camera_widths": 256})
    env = MJWarpLiberoEnv(cfg=cfg, num_envs=n_envs, task_ids=[0, 1])
    try:
        obs, _ = env.reset(randomize=True)
        succeeded = torch.zeros(n_envs, dtype=torch.bool)
        for _ in range(steps // 12):
            with torch.no_grad():
                action, _ = policy.predict_action_batch(env_obs=obs, do_sample=False)
            obs_list, _, _, _, infos = env.chunk_step(action.detach().cpu())
            obs = obs_list[-1]
            succeeded |= infos[-1]["episode"]["success_once"]
        got = int(succeeded.sum())
    finally:
        env.close()

    good, floor = REF["success_16"]
    passed = got >= floor
    print(f"  [{_ok(passed)}] greedy success   GOT {got}/{n_envs}   "
          f"REF {good}/16   min {floor}/16")
    if not passed:
        print("         -> physics is fine if the check above passed, so look at "
              "the observation/action path: image_transform, proprio stats, "
              "normalized_action_to_env_action, gripper sign")
    return passed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--dinov3")
    ap.add_argument("--bert")
    ap.add_argument("--physics-only", action="store_true")
    args = ap.parse_args()

    print("pipeline health -- measuring physics and behaviour, not shapes\n")
    results = [check_arm_authority()]
    if args.physics_only:
        print("\n(--physics-only: the behaviour check was skipped, so an "
              "observation- or action-convention bug would NOT be caught)")
    elif not (args.ckpt and args.dinov3 and args.bert):
        print("  [SKIP] greedy success   needs --ckpt --dinov3 --bert")
        print("         Skipping is not passing: four of the four bugs this "
              "script exists for live downstream of physics.")
    else:
        results.append(check_reference_success(args.ckpt, args.dinov3, args.bert))

    ok = all(results)
    print(f"\n{'ALL CHECKS PASSED' if ok else 'FAILED -- do not trust any number from this pipeline until this is green'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
