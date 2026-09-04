#!/usr/bin/env python3
"""Measure per-body collision-removal throughput upper bounds in MJWarp."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()
from flow_mjwarp_frozen_eval import atomic_json_dump
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--con", type=int, default=1024)
    parser.add_argument("--jac", type=int, default=1600)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--body_regex")
    parser.add_argument("--max_bodies", type=int)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def body_inventory(model: mujoco.MjModel) -> list[dict]:
    records = []
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    for body_id in range(model.nbody):
        geom_ids = [
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == body_id
            and (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]))
        ]
        if not geom_ids:
            continue
        mesh_ids = [
            int(model.geom_dataid[geom_id])
            for geom_id in geom_ids
            if int(model.geom_type[geom_id]) == mesh_type
        ]
        mesh_faces = sum(int(model.mesh_facenum[mesh_id]) for mesh_id in mesh_ids)
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        records.append(
            {
                "body_id": body_id,
                "body_name": name or str(body_id),
                "collision_geom_ids": geom_ids,
                "collision_geom_count": len(geom_ids),
                "collision_mesh_geom_count": len(mesh_ids),
                "collision_mesh_faces": mesh_faces,
            }
        )
    return records


def benchmark(args, model, inits) -> dict:
    env = WarpVecEnv(
        model,
        args.worlds,
        init_states=inits,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        use_cuda_graph=True,
        seed=0,
        substeps=1,  # collision profiling; never steps
    )
    try:
        env.reset(randomize=False)
        controls = np.zeros((args.worlds, model.nu), dtype=np.float32)
        for _ in range(3):
            env.step(controls, return_obs=False)
        wp.synchronize()
        durations = []
        for _ in range(args.repeats):
            env.reset(randomize=False)
            wp.synchronize()
            started = time.perf_counter()
            for _ in range(args.steps):
                env.step(controls, return_obs=False)
            wp.synchronize()
            durations.append(time.perf_counter() - started)
        rates = [args.worlds * args.steps / duration for duration in durations]
        return {
            "durations": durations,
            "rates": rates,
            "median_env_steps_per_second": float(np.median(rates)),
            "cuda_graph_captured": env._graph is not None,
        }
    finally:
        env.close()
        wp.synchronize()


def main() -> None:
    args = parse_args()
    if args.worlds < 1 or args.steps < 1 or args.repeats < 1:
        raise ValueError("worlds, steps, and repeats must be positive")
    if args.max_bodies is not None and args.max_bodies < 1:
        raise ValueError("--max_bodies must be positive")
    wp.set_device(args.device)
    original, inits, task, xml = libero_model_and_inits(args.suite, args.task_id)
    inventory = body_inventory(original)
    if args.body_regex:
        pattern = re.compile(args.body_regex)
        inventory = [item for item in inventory if pattern.search(item["body_name"])]
    inventory.sort(
        key=lambda item: (
            -item["collision_mesh_faces"],
            -item["collision_geom_count"],
            item["body_name"],
        )
    )
    if args.max_bodies is not None:
        inventory = inventory[: args.max_bodies]

    baseline_start = benchmark(
        args, mujoco.MjModel.from_xml_string(xml), inits
    )
    results = []
    for index, body in enumerate(inventory, start=1):
        print(
            f"[{index}/{len(inventory)}] disabling collision body={body['body_name']} "
            f"geoms={body['collision_geom_count']} mesh_faces={body['collision_mesh_faces']}",
            flush=True,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        for geom_id in body["collision_geom_ids"]:
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0
        measurement = benchmark(args, model, inits)
        results.append({**body, **measurement})
    baseline_end = benchmark(args, mujoco.MjModel.from_xml_string(xml), inits)
    baseline_rate = float(
        np.median(
            [
                baseline_start["median_env_steps_per_second"],
                baseline_end["median_env_steps_per_second"],
            ]
        )
    )
    for result in results:
        result["speedup_vs_interleaved_baseline"] = (
            result["median_env_steps_per_second"] / baseline_rate
        )
        result["interpretation"] = (
            "diagnostic upper bound from removing every collision geom on this body; "
            "not a valid simulation configuration"
        )
    results.sort(key=lambda item: -item["speedup_vs_interleaved_baseline"])
    payload = {
        "format_version": 1,
        "suite": args.suite,
        "task_id": args.task_id,
        "task_language": task.language,
        "worlds": args.worlds,
        "steps": args.steps,
        "repeats": args.repeats,
        "baseline_start": baseline_start,
        "baseline_end": baseline_end,
        "interleaved_baseline_median": baseline_rate,
        "results": results,
    }
    atomic_json_dump(payload, args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
