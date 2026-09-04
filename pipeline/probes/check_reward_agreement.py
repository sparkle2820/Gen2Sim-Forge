#!/usr/bin/env python3
"""Does the GPU-side reward agree with LIBERO's own success checker?

Coverage is not correctness. `measure_gpu_reward_coverage.py` says all 40 tasks
now RESOLVE; this says whether the resolved predicates return the SAME VERDICT
as `_check_success`, which is what the reported score actually uses. Training
against a predicate that quietly disagrees means reward climbs while the score
does not, and nothing in the run looks wrong.

Two independent comparisons, deliberately not mixed:

  --mode predicates  (default, CPU only)
      Replay official demonstration states into a LIBERO env. At each frame ask
      LIBERO `_check_success()` and ask `evaluate_goal_predicates` on the same
      MjData. Isolates PREDICATE SEMANTICS: no MJWarp involved, so a
      disagreement here is ours and cannot be blamed on the physics backend.

  --mode backend  (needs a GPU)
      Push the same states into a one-world MJWarp env and compare its
      `site_xpos`/`site_xmat` against CPU MuJoCo. Isolates the BACKEND: mjwarp
      declaring these fields is not proof it fills them, and the whole region
      predicate family reads them.

History worth keeping, because it is what this harness was built to catch. The
first run scored 0.9832 overall, with `in`/`open`/`turnon` exact and every
disagreement inside `on`: 58 false positives (contact was not evaluated at all)
and 7 false negatives. The false negatives were the informative half --
libero_goal t6 "put the cream cheese in the bowl" scored 0/6 true positives,
because the object rests 40 mm above the bowl's origin while the code applied an
invented `dz <= 0.02` band that LIBERO does not have. Both are fixed by
reproducing `On` literally: `B_z <= A_z and check_contact(A,B) and |dxy| < 0.03`.

So: a predicate family can be "supported" on 40/40 tasks and still be the wrong
predicate on one of them, and no amount of self-consistent unit testing surfaces
that. Only comparison against the scorer does.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _cpu_arrays(mjm, d):
    """One-world batched views of a CPU MjData, shaped as WarpVecEnv would.

    Contact comes along because LIBERO's `on` is `... and check_contact(...)`;
    without it this harness would be comparing a different predicate than the
    rollout evaluates.
    """
    import numpy as _np
    ncon = int(d.ncon)
    return (
        d.qpos[None, :].copy(),
        d.site_xpos[None, :, :].copy(),
        d.site_xmat[None, :, :].reshape(1, mjm.nsite, 3, 3).copy(),
        _np.zeros(ncon, dtype=_np.int32),                     # one world
        _np.asarray(d.contact.geom[:ncon], dtype=_np.int32).reshape(ncon, 2),
    )


def _allow_libero_init_states():
    """LIBERO loads its bundled init states with a bare `torch.load`, which
    torch >= 2.6 refuses (`weights_only` now defaults to True). Allowlist the
    numpy globals those files contain instead of flipping `weights_only` off
    globally, so the relaxation stays scoped to LIBERO's own shipped data.

    Guarded and best-effort: on the older torch used elsewhere in this project
    the API is absent and the load already works.
    """
    try:
        import numpy as _np
        import torch
        add = getattr(torch.serialization, "add_safe_globals", None)
        if add is None:
            return
        allow = [_np.ndarray, _np.dtype]
        for path in ("core.multiarray._reconstruct", "dtypes.Float64DType",
                     "dtypes.Float32DType", "dtypes.Int64DType"):
            obj = _np
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                allow.append(obj)
        add(allow)
    except Exception:                      # noqa: BLE001 - never block the check
        pass


def _iter_frames(dataset, demos, stride):
    import h5py
    with h5py.File(dataset, "r") as f:
        names = sorted(f["data"], key=lambda k: int(k.split("_")[1]))[:demos]
        for name in names:
            states = f["data"][name]["states"][:]
            for i in range(0, len(states), stride):
                yield name, i, states[i]


def run_predicates(suites, demos, stride, verbose):
    import mujoco
    from libero.libero import benchmark, get_libero_path
    from warp_libero_reward import (
        _libero_scene, evaluate_goal_predicates, resolve_libero_goal,
    )

    bm = benchmark.get_benchmark_dict()
    rows, grand = [], collections.Counter()
    by_pred = collections.defaultdict(collections.Counter)

    for suite in suites:
        tasks = bm[suite]()
        for tid in range(10):
            task = tasks.get_task(tid)
            dataset = os.path.join(
                get_libero_path("datasets"), suite, f"{task.name}_demo.hdf5"
            )
            if not os.path.isfile(dataset):
                rows.append([suite, tid, "NO_DEMO", 0, 0, 0, 0, 0])
                continue
            env = _libero_scene(suite, tid)
            try:
                mjm = env.env.sim.model._model
                d = env.env.sim.data._data
                specs, _ = resolve_libero_goal(mjm, suite, tid, libero_env=env)
                unsupported = [s for s in specs if s.get("unsupported")]
                if unsupported:
                    rows.append([suite, tid, "UNRESOLVED", 0, 0, 0, 0, 0])
                    continue
                kinds = "+".join(sorted({s["pred"] for s in specs}))
                cm = collections.Counter()
                for _, _, state in _iter_frames(dataset, demos, stride):
                    env.env.sim.set_state_from_flattened(state)
                    env.env.sim.forward()
                    mujoco.mj_forward(mjm, d)
                    ref = bool(env.env._check_success())
                    qpos, sxp, sxm, cw, cg = _cpu_arrays(mjm, d)
                    got = bool(evaluate_goal_predicates(
                        specs, qpos, d.xpos, sxp, sxm, cw, cg)[0][0])
                    cm[(ref, got)] += 1
                n = sum(cm.values())
                tp, tn = cm[(True, True)], cm[(False, False)]
                fp, fn = cm[(False, True)], cm[(True, False)]
                rows.append([suite, tid, kinds, n, tp, tn, fp, fn])
                grand.update(cm)
                by_pred[kinds].update(cm)
                if verbose:
                    print(f"  {suite} t{tid} {kinds}: n={n} agree={(tp+tn)/max(n,1):.3f} "
                          f"FP={fp} FN={fn}", flush=True)
            finally:
                env.close()

    return rows, grand, by_pred


def _perturb(rng, mjm, d, specs, arm_qadrs):
    """Throw the scene into a configuration a demonstration never visits.

    Demo replay only samples the expert manifold. An RL policy early in training
    puts objects where no demonstration ever does -- floating, tipped, wedged
    into a drawer, interpenetrating the table -- and that is exactly where a
    geometric predicate and a contact-based one can part company. Half the draws
    are aimed at the DECISION BOUNDARY (a few cm around the goal, where a
    disagreement is one threshold wide) and half are scattered far off it.
    """
    from warp_libero_reward import _ARTICULATION_MODE
    for s in specs:
        if s["pred"] in _ARTICULATION_MODE:
            for qadr in s["qadrs"]:
                lo, hi = s["accept"]
                lo = -1.0 if lo == -np.inf else lo
                hi = 1.0 if hi == np.inf else hi
                span = max(hi - lo, 0.2)
                d.qpos[qadr] = rng.uniform(lo - span, hi + span)
            continue
        adr = s["tgtA"]["adr"]
        if adr is None:
            continue
        if s["tgtB"]["ref"] == "site":
            target = d.site_xpos[s["tgtB"]["sid"]].copy()
        elif s["adrB"] is not None:
            target = d.qpos[s["adrB"]:s["adrB"] + 3].copy()
        else:
            target = d.xpos[s["bidB"]].copy()
        scale = 0.06 if rng.random() < 0.5 else 0.35        # boundary vs far
        d.qpos[adr:adr + 3] = target + rng.uniform(-scale, scale, size=3)
        q = rng.normal(size=4)
        d.qpos[adr + 3:adr + 7] = q / np.linalg.norm(q)     # any orientation
    if arm_qadrs and rng.random() < 0.3:
        for qadr, lo, hi in arm_qadrs:
            d.qpos[qadr] = rng.uniform(lo, hi)


def run_stress(suites, samples, seed, verbose):
    """Confusion matrix on perturbed (off-manifold) states."""
    import mujoco
    from libero.libero import benchmark
    from warp_libero_reward import (
        _libero_scene, evaluate_goal_predicates, resolve_libero_goal,
    )

    bm = benchmark.get_benchmark_dict()
    rows, grand = [], collections.Counter()
    by_pred = collections.defaultdict(collections.Counter)

    for suite in suites:
        bm[suite]()
        for tid in range(10):
            env = _libero_scene(suite, tid)
            try:
                mjm = env.env.sim.model._model
                d = env.env.sim.data._data
                specs, _ = resolve_libero_goal(mjm, suite, tid, libero_env=env)
                if any(s.get("unsupported") for s in specs):
                    rows.append([suite, tid, "UNRESOLVED", 0, 0, 0, 0, 0])
                    continue
                arm_qadrs = []
                for jid in range(mjm.njnt):
                    nm = (mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) or "")
                    lo, hi = mjm.jnt_range[jid]
                    if "robot" in nm and hi > lo:
                        arm_qadrs.append((int(mjm.jnt_qposadr[jid]), float(lo), float(hi)))
                kinds = "+".join(sorted({s["pred"] for s in specs}))
                base = d.qpos.copy()
                rng = np.random.default_rng(seed + 1000 * tid)
                cm = collections.Counter()
                for _ in range(samples):
                    d.qpos[:] = base
                    d.qvel[:] = 0.0
                    mujoco.mj_forward(mjm, d)          # site frames before use
                    _perturb(rng, mjm, d, specs, arm_qadrs)
                    env.env.sim.forward()
                    mujoco.mj_forward(mjm, d)
                    ref = bool(env.env._check_success())
                    qpos, sxp, sxm, cw, cg = _cpu_arrays(mjm, d)
                    got = bool(evaluate_goal_predicates(
                        specs, qpos, d.xpos, sxp, sxm, cw, cg)[0][0])
                    cm[(ref, got)] += 1
                n = sum(cm.values())
                tp, tn = cm[(True, True)], cm[(False, False)]
                fp, fn = cm[(False, True)], cm[(True, False)]
                rows.append([suite, tid, kinds, n, tp, tn, fp, fn])
                grand.update(cm)
                by_pred[kinds].update(cm)
                if verbose:
                    print(f"  {suite} t{tid} {kinds}: n={n} TP={tp} "
                          f"agree={(tp+tn)/max(n,1):.4f} FP={fp} FN={fn}", flush=True)
            finally:
                env.close()
    return rows, grand, by_pred


def run_random(suites, episodes, steps, stride, seed, verbose):
    """Confusion matrix along random-action rollouts -- the closest cheap stand-in
    for an untrained policy's own state distribution."""
    import mujoco
    from libero.libero import benchmark
    from warp_libero_reward import (
        _libero_scene, evaluate_goal_predicates, resolve_libero_goal,
    )

    bm = benchmark.get_benchmark_dict()
    rows, grand = [], collections.Counter()
    by_pred = collections.defaultdict(collections.Counter)

    for suite in suites:
        bm[suite]()
        for tid in range(10):
            env = _libero_scene(suite, tid)
            try:
                mjm = env.env.sim.model._model
                d = env.env.sim.data._data
                specs, _ = resolve_libero_goal(mjm, suite, tid, libero_env=env)
                if any(s.get("unsupported") for s in specs):
                    rows.append([suite, tid, "UNRESOLVED", 0, 0, 0, 0, 0])
                    continue
                kinds = "+".join(sorted({s["pred"] for s in specs}))
                rng = np.random.default_rng(seed + 1000 * tid)
                # NOT mjm.nu: that is the actuator count (9 here), while the OSC
                # controller consumes a 7-D command. Using nu asserts out.
                nu = int(env.env.action_dim)
                cm = collections.Counter()
                for _ in range(episodes):
                    env.reset()
                    for t in range(steps):
                        env.step(rng.uniform(-1.0, 1.0, size=nu))
                        if t % stride:
                            continue
                        mujoco.mj_forward(mjm, d)
                        ref = bool(env.env._check_success())
                        qpos, sxp, sxm, cw, cg = _cpu_arrays(mjm, d)
                        got = bool(evaluate_goal_predicates(
                            specs, qpos, d.xpos, sxp, sxm, cw, cg)[0][0])
                        cm[(ref, got)] += 1
                n = sum(cm.values())
                tp, tn = cm[(True, True)], cm[(False, False)]
                fp, fn = cm[(False, True)], cm[(True, False)]
                rows.append([suite, tid, kinds, n, tp, tn, fp, fn])
                grand.update(cm)
                by_pred[kinds].update(cm)
                if verbose:
                    print(f"  {suite} t{tid} {kinds}: n={n} TP={tp} "
                          f"agree={(tp+tn)/max(n,1):.4f} FP={fp} FN={fn}", flush=True)
            finally:
                env.close()
    return rows, grand, by_pred


def run_backend(suite, tid, demos, stride, con, jac):
    """Same qpos into both engines; compare the STATE and the VERDICT.

    Predicate-mode agreement is measured entirely on CPU MuJoCo, so it says
    nothing about whether MJWarp reports the same site frames and the same
    contact list. Contact especially: MJWarp runs its own broad/narrow phase, and
    `on` is gated on contact, so a contact-set difference would move the verdict
    even with the semantics settled.
    """
    import mujoco
    from libero.libero import get_libero_path, benchmark
    from warp_libero_reward import (
        _libero_scene, evaluate_goal_predicates, resolve_libero_goal,
    )
    from warp_vec_env import WarpVecEnv, libero_model_and_inits

    _allow_libero_init_states()
    mjm, inits, _task, _ = libero_model_and_inits(suite, tid)
    scene = _libero_scene(suite, tid)
    try:
        specs, _ = resolve_libero_goal(mjm, suite, tid, libero_env=scene)
    finally:
        scene.close()
    dataset = os.path.join(
        get_libero_path("datasets"), suite,
        f"{benchmark.get_benchmark_dict()[suite]().get_task(tid).name}_demo.hdf5",
    )
    env = WarpVecEnv(mjm, 1, init_states=inits, nconmax_per_world=con,
                     njmax_per_world=jac,
        substeps=1,  # predicate agreement only; never steps
    )
    env.reset(randomize=False)
    d = mujoco.MjData(mjm)
    worst_pos = worst_mat = 0.0
    n = agree = 0
    for _, _, state in _iter_frames(dataset, demos, stride):
        nq = mjm.nq
        qpos = np.asarray(state[1:1 + nq], dtype=np.float64)[None, :]
        env.set_state(qpos.astype(np.float32))
        d.qpos[:] = qpos[0]
        d.qvel[:] = 0.0
        mujoco.mj_forward(mjm, d)

        wp_pos, wp_mat = env.site_xpos(), env.site_xmat()
        worst_pos = max(worst_pos, float(np.abs(wp_pos[0] - d.site_xpos).max()))
        worst_mat = max(
            worst_mat,
            float(np.abs(wp_mat[0] - d.site_xmat.reshape(mjm.nsite, 3, 3)).max()),
        )
        cw, cg = env.contact_pairs()
        gpu = bool(evaluate_goal_predicates(
            specs, env.observe(to_host=True)["qpos"], d.xpos, wp_pos, wp_mat, cw, cg
        )[0][0])

        ncon = int(d.ncon)
        cpu = bool(evaluate_goal_predicates(
            specs, qpos, d.xpos,
            d.site_xpos[None].copy(),
            d.site_xmat[None].reshape(1, mjm.nsite, 3, 3).copy(),
            np.zeros(ncon, dtype=np.int32),
            np.asarray(d.contact.geom[:ncon], dtype=np.int32).reshape(ncon, 2),
        )[0][0])
        agree += int(gpu == cpu)
        n += 1
    return n, worst_pos, worst_mat, agree


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",
                    choices=("predicates", "stress", "random", "backend"),
                    default="predicates")
    ap.add_argument("--suites", nargs="*", default=SUITES)
    ap.add_argument("--task_id", type=int, default=0, help="backend mode only")
    ap.add_argument("--demos", type=int, default=2)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--con", type=int, default=1024)
    ap.add_argument("--jac", type=int, default=1600)
    ap.add_argument("--samples", type=int, default=200, help="stress mode")
    ap.add_argument("--episodes", type=int, default=2, help="random mode")
    ap.add_argument("--steps", type=int, default=150, help="random mode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.mode == "backend":
        n, wp, wm, agree = run_backend(
            args.suites[0], args.task_id, args.demos, args.stride, args.con, args.jac
        )
        print(f"MJWarp vs CPU MuJoCo over {n} demo states "
              f"({args.suites[0]} t{args.task_id}):")
        print(f"  max |site_xpos diff| = {wp:.3e}")
        print(f"  max |site_xmat diff| = {wm:.3e}")
        print(f"  goal verdict agreement = {agree}/{n} = {agree/max(n,1):.4f}")
        ok = wp < 1e-5 and wm < 1e-5 and agree == n
        print("VERDICT:", "PASS" if ok else "FAIL -- the GPU reward path diverges")
        return 0 if ok else 1

    if args.mode == "stress":
        rows, grand, by_pred = run_stress(
            args.suites, args.samples, args.seed, args.verbose)
    elif args.mode == "random":
        rows, grand, by_pred = run_random(
            args.suites, args.episodes, args.steps, args.stride, args.seed,
            args.verbose)
    else:
        rows, grand, by_pred = run_predicates(
            args.suites, args.demos, args.stride, args.verbose)
    print("%-16s %3s %-10s %6s %6s %6s %6s %6s %8s"
          % ("suite", "tid", "preds", "n", "TP", "TN", "FP", "FN", "agree"))
    print("-" * 86)
    for r in rows:
        n = r[3]
        agree = (r[4] + r[5]) / n if n else float("nan")
        print("%-16s %3s %-10s %6d %6d %6d %6d %6d %8.4f"
              % (r[0], r[1], r[2], n, r[4], r[5], r[6], r[7], agree))

    n = sum(grand.values())
    tp, tn = grand[(True, True)], grand[(False, False)]
    fp, fn = grand[(False, True)], grand[(True, False)]
    print("-" * 86)
    print(f"总计 n={n}  一致率={(tp+tn)/max(n,1):.4f}  "
          f"FP(我们说成功、LIBERO 说没有)={fp}  FN(漏报)={fn}")
    print("\n按谓词种类：")
    for kinds, cm in sorted(by_pred.items()):
        m = sum(cm.values())
        a = (cm[(True, True)] + cm[(False, False)]) / max(m, 1)
        print(f"  {kinds:12s} n={m:6d} 一致={a:.4f} "
              f"FP={cm[(False, True)]:5d} FN={cm[(True, False)]:5d}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows,
                       "grand": {f"{k[0]}_{k[1]}": v for k, v in grand.items()},
                       "by_pred": {k: {f"{a}_{b}": v for (a, b), v in c.items()}
                                   for k, c in by_pred.items()}},
                      fh, indent=1, ensure_ascii=False)
        print("written:", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
