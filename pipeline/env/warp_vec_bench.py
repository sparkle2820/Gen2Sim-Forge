#!/usr/bin/env python3
"""
Throughput + correctness benchmark for WarpVecEnv (batched GPU LIBERO sim).

Shows how total env-steps/s scales with the number of parallel worlds, which is
the whole point of the mujoco_warp backend. Also runs a determinism check
(identical init + identical ctrl => identical worlds) and prints a single-world
CPU mujoco reference so the GPU crossover is visible.

Run on the LXC GPU 1 (24 GiB) for the full curve:
  ssh ...
  source "$HOME"/miniconda3/bin/activate openvla-oft
  export PYTHONPATH=${MUJOCO_WARP_ROOT:-$HOME/sim/mujoco_warp}:$PYTHONPATH      # REPO ROOT (contains mujoco_warp/)
  export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=osmesa
  cd ${PROJECT_ROOT:-$HOME/openvla-oft}
  python scripts/warp_vec_bench.py --worlds 1,64,256,1024,4096

Works fine on the 8 GiB laptop too (measured N=2048 at <2 GiB — budgets are
per-world and memory stays nearly flat):
  PYTHONPATH=~/sim/mujoco_warp MUJOCO_GL=egl python scripts/warp_vec_bench.py \
    --worlds 1,64,256,1024,2048 --con 64 --jac 128 --simplify
"""
import argparse
import gc
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from warp_vec_env import (  # noqa: E402
    MJWARP_COMPATIBILITY_MODES,
    WarpVecEnv,
    libero_model_and_inits,
)


def gpu_mem_used_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return float("nan")


def cpu_reference(mjm, steps=100) -> float:
    """Single-world CPU mj_step throughput (no controller), for comparison."""
    import mujoco
    d = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, d)
    for _ in range(5):
        mujoco.mj_step(mjm, d)
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(mjm, d)
    return steps / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--worlds", default="1,8,32", help="comma-separated world counts")
    ap.add_argument("--steps", type=int, default=50, help="timed sim steps per config")
    ap.add_argument("--repeats", type=int, default=3,
                    help="timed windows per config; reset to the same state before each")
    ap.add_argument("--con", type=int, default=1024, help="nconmax PER WORLD (make_data semantics; keep tight, mildly costly if oversized)")
    ap.add_argument("--jac", type=int, default=1600, help="njmax per world")
    ap.add_argument("--solver_iters", type=int, default=None, help="override solver iterations (default: model's)")
    ap.add_argument("--no_contacts", action="store_true", help="disable collision (shows the flat-scaling ceiling)")
    ap.add_argument("--no_graph", action="store_true",
                    help="disable CUDA-graph capture (graph capture of big-budget models can OOM)")
    ap.add_argument("--verify_cpu", action="store_true",
                    help="cross-engine check: warp (f32) vs CPU mujoco (f64) trajectory divergence")
    ap.add_argument("--verify_controlled", action="store_true",
                    help="cross-engine check under a deterministic nonzero control sequence")
    ap.add_argument("--simplify", action="store_true",
                    help="merge task-object collision into bounding boxes (then --con 64 --jac 128 suffices)")
    ap.add_argument("--coacd_output",
                    help="recorded CoACD output root for an in-memory collision candidate")
    ap.add_argument("--coacd_bodies", nargs="+",
                    help="exact compiled MJCF body names to replace")
    ap.add_argument("--coacd_asset",
                    help="asset key when the CoACD output contains multiple assets")
    ap.add_argument("--coacd_translation", nargs=3, type=float, default=(0.0, 0.0, 0.0),
                    help="body-local xyz translation applied to every CoACD part")
    ap.add_argument(
        "--mjwarp_compatibility",
        choices=MJWARP_COMPATIBILITY_MODES,
        default="strict",
    )
    ap.add_argument("--position_control", action="store_true",
                    help="convert actuators to the same PD position servos used by warp_ppo")
    ap.add_argument("--kp", type=float, default=100.0)
    ap.add_argument("--kv", type=float, default=10.0)
    args = ap.parse_args()
    if args.simplify and args.coacd_output:
        ap.error("--simplify and --coacd_output are mutually exclusive")
    if bool(args.coacd_output) != bool(args.coacd_bodies):
        ap.error("--coacd_output and --coacd_bodies must be provided together")
    if args.steps < 1 or args.repeats < 1:
        ap.error("--steps and --repeats must be positive")

    world_list = [int(x) for x in args.worlds.split(",") if x]
    mjm, inits, task, xml = libero_model_and_inits(args.suite, args.task_id)
    print(f"task: {task.language}")
    print(f"model: nq={mjm.nq} nv={mjm.nv} nu={mjm.nu}")

    # CPU reference on the ORIGINAL model — a fixed baseline so 'vs CPU' is
    # comparable across runs. (Computing it after --simplify would use the
    # simplified model's much-faster CPU rate and collapse the ratio — a bug.)
    ref = cpu_reference(mjm)
    print(f"\nCPU mujoco reference (1 world, mj_step only, UNSIMPLIFIED): {ref:,.0f} steps/s\n")

    if args.simplify:
        from warp_collision_simplify import merge_object_collision
        mjm, stats = merge_object_collision(mjm, xml)
        print(f"simplified collision: {stats['collision_geoms_before']} -> "
              f"{stats['collision_geoms_after']} geoms "
              f"({stats['geoms_removed']} removed across {stats['bodies_merged']} objects)\n")

    if args.coacd_output:
        from mjcf_coacd_candidate import apply_coacd_to_model_xml

        mjm, xml, stats = apply_coacd_to_model_xml(
            mjm,
            xml,
            args.coacd_output,
            args.coacd_bodies,
            asset_name=args.coacd_asset,
            part_translation=tuple(args.coacd_translation),
        )
        print(
            "CoACD runtime candidate: "
            f"{stats['collision_geoms_before']} -> "
            f"{stats['collision_geoms_after']} collision geoms; "
            f"removed={stats['removed_collision_geoms']} "
            f"added={stats['added_collision_mesh_geoms']} "
            f"inertia_delta={stats['body_inertial_max_delta']:.3e}\n"
        )
        candidate_ref = cpu_reference(mjm)
        print(
            "CPU mujoco reference (1 world, mj_step only, CoACD candidate): "
            f"{candidate_ref:,.0f} steps/s\n"
        )

    if args.position_control:
        from warp_position_control import make_position_actuators
        make_position_actuators(mjm, kp=args.kp, kv=args.kv)
        print(f"position actuators: kp={args.kp:g}, kv={args.kv:g}\n")

    if args.verify_cpu:
        import mujoco
        wenv = WarpVecEnv(mjm, 1, init_states=inits,
                          nconmax_per_world=args.con, njmax_per_world=args.jac,
                          mjwarp_compatibility=args.mjwarp_compatibility,
            substeps=1,  # ⚠️ was the implicit default; NOT reviewed against this benchmark's loop
        )
        q0 = inits[0, 1:1 + mjm.nq].astype(np.float64)
        wenv.set_state(q0.astype(np.float32))
        md = mujoco.MjData(mjm); md.qpos[:] = q0
        mujoco.mj_forward(mjm, md)
        act0 = np.zeros((1, mjm.nu), dtype=np.float32)
        for k in range(1, 101):
            wenv.step(act0, return_obs=False); mujoco.mj_step(mjm, md)
            if k in (1, 25, 100):
                dq = float(np.abs(wenv.observe(to_host=True)["qpos"][0].astype(np.float64) - md.qpos).max())
                print(f"verify_cpu: max|qpos diff| @step {k}: {dq:.2e}")
        wenv.close()
        print("(f32-vs-f64 drift ~1e-7..1e-5 over 100 steps = engines agree)\n")

    if args.verify_controlled:
        import mujoco
        wenv = WarpVecEnv(mjm, 1, init_states=inits,
                          nconmax_per_world=args.con, njmax_per_world=args.jac,
                          mjwarp_compatibility=args.mjwarp_compatibility,
            substeps=1,  # ⚠️ was the implicit default; NOT reviewed against this benchmark's loop
        )
        q0 = inits[0, 1:1 + mjm.nq].astype(np.float64)
        v0 = inits[0, 1 + mjm.nq:1 + mjm.nq + mjm.nv].astype(np.float64)
        wenv.set_state(q0.astype(np.float32), v0.astype(np.float32))
        md = mujoco.MjData(mjm)
        md.qpos[:] = q0; md.qvel[:] = v0
        mujoco.mj_forward(mjm, md)

        lo = mjm.actuator_ctrlrange[:, 0].astype(np.float64).copy()
        hi = mjm.actuator_ctrlrange[:, 1].astype(np.float64).copy()
        limited = mjm.actuator_ctrllimited.astype(bool)
        lo[~limited], hi[~limited] = -1.0, 1.0
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        if args.position_control:
            base = mid.copy()
            for actuator_id in range(mjm.nu):
                joint_id = int(mjm.actuator_trnid[actuator_id, 0])
                if joint_id >= 0:
                    base[actuator_id] = q0[int(mjm.jnt_qposadr[joint_id])]
            base = np.clip(base, lo, hi)
            label = "initial joint targets + deterministic 2%-range sinusoid"
        else:
            base = mid
            label = "deterministic 2%-range sinusoidal controls"
        print(f"controlled verify: {label}")
        for k in range(1, 101):
            phase = 0.11 * k + 0.37 * np.arange(mjm.nu)
            ctrl = np.clip(base + 0.02 * half * np.sin(phase), lo, hi)
            wenv.step(ctrl.astype(np.float32)[None, :], return_obs=False)
            md.ctrl[:] = ctrl
            mujoco.mj_step(mjm, md)
            if k in (1, 25, 100):
                wobs = wenv.observe(to_host=True)
                dq = float(np.abs(wobs["qpos"][0].astype(np.float64) - md.qpos).max())
                dv = float(np.abs(wobs["qvel"][0].astype(np.float64) - md.qvel).max())
                print(f"verify_controlled: max|qpos diff|={dq:.2e}, "
                      f"max|qvel diff|={dv:.2e} @step {k}")
        wenv.close()
        print()

    # determinism check at N=4: identical init + zero ctrl => identical worlds
    envc = WarpVecEnv(
        mjm,
        4,
        init_states=inits,
        nconmax_per_world=args.con,
        njmax_per_world=args.jac,
        mjwarp_compatibility=args.mjwarp_compatibility,
        substeps=1,  # ⚠️ was the implicit default; NOT reviewed against this benchmark's loop
    )
    print(f"MJWarp compatibility: {envc.mjwarp_compatibility}")
    q0 = inits[0, 1 : 1 + mjm.nq]
    envc.set_state(np.tile(q0, (4, 1)))
    for _ in range(30):
        envc.step(np.zeros((4, mjm.nu), dtype=np.float32), return_obs=False)
    qp = envc.observe(to_host=True)["qpos"]
    ok = np.allclose(qp[0], qp[3], atol=1e-5)
    print(f"determinism (same init+ctrl => same state across worlds): {'PASS' if ok else 'FAIL'}\n")
    envc.close()

    env_kw = dict(nconmax_per_world=args.con, njmax_per_world=args.jac,
                  solver_iterations=args.solver_iters, disable_contacts=args.no_contacts,
                  use_cuda_graph=not args.no_graph,
                  mjwarp_compatibility=args.mjwarp_compatibility)
    print(f"{'worlds':>7} {'ms/iter':>9} {'env-steps/s':>13} {'vs CPU':>8} {'GPU MiB':>9}   "
          f"(contacts={'off' if args.no_contacts else 'on'})")
    for N in world_list:
        try:
            env = WarpVecEnv(mjm, N, init_states=inits, **env_kw,
                substeps=1,  # ⚠️ was the implicit default; NOT reviewed against this benchmark's loop
            )
            env.reset(randomize=False)
            act = np.zeros((N, mjm.nu), dtype=np.float32)
            for _ in range(3):
                env.step(act, return_obs=False)  # JIT warm + CUDA-graph capture
            import warp as wp
            if env._init_qpos_bank is not None:
                timing_idx = np.arange(N) % env._init_qpos_bank.shape[0]
                timing_qpos = env._init_qpos_bank[timing_idx]
                timing_qvel = env._init_qvel_bank[timing_idx]
            else:
                timing_qpos = np.tile(mjm.qpos0.astype(np.float32), (N, 1))
                timing_qvel = np.zeros((N, mjm.nv), dtype=np.float32)
            durations = []
            for _ in range(args.repeats):
                # mjw.step starts with forward(). Avoid an extra full forward here:
                # repeated reset()->forward() retains large temporary workspaces on
                # memory-constrained GPUs and contaminates multi-window timing.
                env._write_qpos(timing_qpos)
                env._write_qvel(timing_qvel)
                env._d.time.zero_()
                env._d.qacc_warmstart.zero_()
                wp.synchronize()
                t0 = time.perf_counter()
                for _ in range(args.steps):
                    env.step(act, return_obs=False)  # pure sim throughput (no host sync)
                wp.synchronize()
                durations.append(time.perf_counter() - t0)
            dt = float(np.median(durations))
            eps = N * args.steps / dt
            print(f"{N:>7} {dt/args.steps*1000:>9.2f} {eps:>13,.0f} {eps/ref:>7.1f}x {gpu_mem_used_mib():>9.0f}")
            env.close()
            del env
            gc.collect()
            wp.synchronize()
        except Exception as e:
            print(f"{N:>7}  FAILED: {type(e).__name__}: {str(e)[:70]}")
            break


if __name__ == "__main__":
    main()
