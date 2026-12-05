#!/usr/bin/env python3
"""Smoke-test staged reward on an official LIBERO demonstration.

The recorded states are copied into a one-world MJWarp environment. Reward and
stage detection are then evaluated through the same batched MJWarp state path
used by PPO; native MuJoCo is only used once by `libero_model_and_inits` to
compile the task model.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_libero_reward import make_libero_reward_fn
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--demo_id", type=int, default=0)
    ap.add_argument("--dataset", default=None,
                    help="demo HDF5 path; default resolves LIBERO's configured datasets dir")
    ap.add_argument("--con", type=int, default=1024)
    ap.add_argument("--jac", type=int, default=1600)
    args = ap.parse_args()

    model, inits, task, _xml = libero_model_and_inits(args.suite, args.task_id)
    if args.dataset is None:
        from libero.libero import get_libero_path

        dataset = os.path.join(
            get_libero_path("datasets"), args.suite, f"{task.name}_demo.hdf5"
        )
    else:
        dataset = os.path.expanduser(args.dataset)
    if not os.path.isfile(dataset):
        raise FileNotFoundError(
            f"LIBERO demonstration not found: {dataset}; pass --dataset explicitly"
        )
    with h5py.File(dataset, "r") as f:
        states = f["data"][f"demo_{args.demo_id}"]["states"][:]

    reward_fn = make_libero_reward_fn(
        model,
        args.suite,
        args.task_id,
        reward_mode="staged",
        w_reach=1.0,
    )
    env = WarpVecEnv(
        model,
        1,
        init_states=inits,
        reward_fn=reward_fn,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        substeps=1,  # ⚠️ was the implicit default; NOT reviewed
    )

    first = states[0]
    env.set_state(
        first[1:1 + model.nq][None],
        first[1 + model.nq:1 + model.nq + model.nv][None],
    )
    reward_fn.reset(env)

    snapshots = {}
    first_success = None
    try:
        for step, state in enumerate(states):
            env.set_state(
                state[1:1 + model.nq][None],
                state[1 + model.nq:1 + model.nq + model.nv][None],
            )
            reward, done = reward_fn(env)
            c = reward_fn.last_components()
            row = {
                "step": step,
                "reward": float(reward[0]),
                "potential": float(c["potential"][0]),
                "reach": float(c["reach_score"][0]),
                "grasp": float(c["grasp_score"][0]),
                "lift": float(c["lift_score"][0]),
                "transport": float(c["transport_score"][0]),
                "place": float(c["place_score"][0]),
                "xy": float(c["xy_distance"][0]),
                "dz": float(c["z_distance"][0]),
            }
            snapshots.setdefault("initial", row)
            if c["grasped"][0] and "grasped" not in snapshots:
                snapshots["grasped"] = row
            if c["lifted"][0] and "lifted" not in snapshots:
                snapshots["lifted"] = row
            if c["transported"][0] and "transported" not in snapshots:
                snapshots["transported"] = row
            if done[0]:
                snapshots["placed"] = row
                first_success = step
                break
    finally:
        env.close()

    expected = ("initial", "grasped", "lifted", "transported", "placed")
    missing = [name for name in expected if name not in snapshots]
    if missing:
        raise AssertionError(f"demo did not exercise staged reward states: {missing}")
    indices = [snapshots[name]["step"] for name in expected]
    if indices != sorted(indices):
        raise AssertionError(f"reward stages are out of order: {dict(zip(expected, indices))}")
    potentials = [snapshots[name]["potential"] for name in expected]
    if snapshots["placed"]["potential"] <= snapshots["transported"]["potential"]:
        raise AssertionError(
            f"placed potential must beat transport/hover: {potentials}"
        )
    if snapshots["placed"]["xy"] >= 0.03:
        raise AssertionError(f"placed xy gate is too loose: {snapshots['placed']['xy']}")

    for name in expected:
        row = snapshots[name]
        print(
            f"{name:11s} step={row['step']:3d} reward={row['reward']:+.3f} "
            f"potential={row['potential']:.3f} r/g/l/t/p="
            f"{row['reach']:.2f}/{row['grasp']:.2f}/{row['lift']:.2f}/"
            f"{row['transport']:.2f}/{row['place']:.2f} "
            f"xy={row['xy']:.4f} dz={row['dz']:.4f}"
        )
    print(f"PASS: staged MJWarp reward reaches success at demo step {first_success}")


if __name__ == "__main__":
    main()
