#!/usr/bin/env python3
"""Batched reward / success for LIBERO tasks on WarpVecEnv.

LIBERO's own success (`_check_success`) walks the BDDL goal predicates over a
single robosuite env -- inherently per-env and CPU-bound. Online RL needs a
reward every step, so a CPU checker in the loop would throttle the 384-world GPU
rollout and spend exactly the throughput MJWarp exists to provide. This module
evaluates the same predicates over MJWarp's batched state instead: one cheap
vectorised op for all N worlds, no CPU MuJoCo step and no LIBERO env in the
rollout path.

Supported goal predicates, covering 40/40 LIBERO tasks:

    on(A, B)            object on object, or object on a region site
    in(A, region)       object inside a region site
    open|close(X)       articulation, ANY / ALL over the region's joints
    turnon|turnoff(X)   ditto

Fidelity is measured, not asserted. `check_reward_agreement.py` replays official
demonstrations and compares this module's verdict against `_check_success`
frame by frame; the recorded result is 4163/4163 on all four suites, 0 false
positives and 0 false negatives, plus a MJWarp-vs-CPU backend check. Rerun it
after touching anything here -- a reward that silently disagrees with the scorer
makes training look healthy while the score does not move.

Every threshold comes from LIBERO rather than from tuning. Two of its
conventions look like bugs and are reproduced deliberately (see `site_under`),
because the goal is to reproduce the checker's verdict, not to improve it.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import numpy as np
import mujoco


def _free_joint_info(mjm, obj_name):
    """Return free-joint qpos/dof addresses and body id; addresses are None for fixtures."""
    bid = -1
    for cand in (obj_name + "_main", obj_name):
        b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, cand)
        if b != -1:
            bid = b
            break
    if bid == -1:
        raise KeyError(f"no body for object '{obj_name}'")
    jadr, jnum = mjm.body_jntadr[bid], mjm.body_jntnum[bid]
    if jnum > 0 and mjm.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
        return int(mjm.jnt_qposadr[jadr]), int(mjm.jnt_dofadr[jadr]), bid
    return None, None, bid  # static body (fixture)


def _body_xy_halfextent(mjm, bid):
    """Rough xy half-extent of a body from its geoms' AABBs (for footprint tol)."""
    hs = []
    for i in range(mjm.ngeom):
        if mjm.geom_bodyid[i] == bid:
            hs.append(mjm.geom_aabb[i][3:5])
    return float(np.max(hs)) if hs else 0.05


def _site_info(mjm, name):
    """Resolve a LIBERO *region* to a compiled site. Returns (sid, size) or None.

    Region goals (`basket_1_contain_region`, `flat_stove_1_cook_region`, ...) are
    sites, not bodies — `_free_joint_info` raises `no body for object ...` on them,
    which is why 8 of the 40 tasks used to be unresolvable.
    """
    sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        return None
    return int(sid), np.array(mjm.site_size[sid], dtype=np.float64).copy()


def _resolve_target(mjm, name):
    """Resolve a goal argument to either a body (movable/static) or a site.

    Body first, so the pre-existing object-to-object `on` path is unchanged.
    """
    try:
        adr, dadr, bid = _free_joint_info(mjm, name)
        return {"ref": "body", "adr": adr, "dadr": dadr, "bid": bid, "name": name}
    except KeyError:
        site = _site_info(mjm, name)
        if site is None:
            raise KeyError(
                f"'{name}' is neither a body nor a site in the compiled model"
            )
        sid, size = site
        return {
            "ref": "site", "sid": sid, "size": size, "name": name,
            "parent_bid": int(mjm.site_bodyid[sid]),
        }


def _accepting_interval(predicate, lo, hi, samples=4001, tol=1e-12):
    """Recover the qpos interval on which one of LIBERO's own articulation
    predicates is True, by probing that predicate rather than transcribing it.

    Why probing instead of copying the numbers: the thresholds live per object
    class and the comparison *directions disagree between classes* --
    `Microwave.is_open` is `qpos < max(open_ranges)` with negative ranges, while
    `ShortCabinet.is_open` is `qpos > min(open_ranges)` with positive ones. A
    hand-transcribed table would be a sign error waiting to happen, and it would
    silently drift if LIBERO ever retunes a class. Probing makes LIBERO's code
    the single source of truth.

    Asserts the accepting set is one contiguous run; anything else means the
    predicate is not a simple threshold and must not be summarised as an
    interval.
    """
    grid = np.linspace(lo, hi, samples)
    hits = np.array([bool(predicate(float(q))) for q in grid])
    if not hits.any():
        raise ValueError(f"predicate never true on [{lo}, {hi}]")
    idx = np.flatnonzero(hits)
    if np.any(np.diff(idx) != 1):
        raise ValueError(
            f"predicate accepts a non-contiguous qpos set on [{lo}, {hi}]; "
            "it cannot be represented as an interval"
        )

    def _edge(inside, outside):
        # bisect the True/False boundary; endpoints at the scan edge stay open
        for _ in range(200):
            if abs(inside - outside) <= tol:
                break
            mid = 0.5 * (inside + outside)
            if predicate(float(mid)):
                inside = mid
            else:
                outside = mid
        return inside

    first, last = int(idx[0]), int(idx[-1])
    low = -np.inf if first == 0 else _edge(grid[first], grid[first - 1])
    high = np.inf if last == samples - 1 else _edge(grid[last], grid[last + 1])
    return float(low), float(high)


def _name(mjm, obj_type, obj_id):
    return mujoco.mj_id2name(mjm, obj_type, obj_id) or ""


def _ids_from_names(mjm, obj_type, names, label):
    ids = []
    for name in names:
        obj_id = mujoco.mj_name2id(mjm, obj_type, name)
        if obj_id < 0:
            raise KeyError(f"{label} {name!r} not found in compiled model")
        ids.append(obj_id)
    return ids


def _deepest_descendant(mjm, root_bid):
    descendants = []
    for bid in range(mjm.nbody):
        depth, parent = 0, bid
        while parent > 0 and parent != root_bid:
            parent = int(mjm.body_parentid[parent])
            depth += 1
        if parent == root_bid:
            descendants.append((depth, bid))
    return max(descendants, default=(0, root_bid))[1]


def _common_ancestor(mjm, body_ids):
    paths = []
    for bid in body_ids:
        path = []
        while bid >= 0:
            path.append(bid)
            if bid == 0:
                break
            bid = int(mjm.body_parentid[bid])
        paths.append(path)
    common = set(paths[0]).intersection(*paths[1:])
    return next(bid for bid in paths[0] if bid in common)


def _resolve_manipulator_parts(
    mjm,
    eef_body: Optional[str],
    finger_tip_bodies: Optional[Sequence[str]],
    gripper_joints: Optional[Sequence[str]],
):
    """Resolve a two-finger gripper without assuming an LXC or Panda prefix.

    Public callers can provide names explicitly. Otherwise the LIBERO-style
    model is discovered from joint ranges and the compiled body hierarchy.
    """
    if gripper_joints is not None:
        joint_ids = _ids_from_names(
            mjm, mujoco.mjtObj.mjOBJ_JOINT, gripper_joints, "gripper joint"
        )
    else:
        joint_ids = []
        for jid in range(mjm.njnt):
            name = _name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid).lower()
            width = float(mjm.jnt_range[jid, 1] - mjm.jnt_range[jid, 0])
            if ("finger" in name or "gripper" in name) and 0 < width <= 0.1:
                joint_ids.append(jid)
    if len(joint_ids) != 2:
        names = [_name(mjm, mujoco.mjtObj.mjOBJ_JOINT, jid) for jid in joint_ids]
        raise ValueError(
            "staged reward needs exactly two gripper joints; auto-discovery "
            f"found {names}. Pass gripper_joints=(left, right)."
        )

    joint_body_ids = [int(mjm.jnt_bodyid[jid]) for jid in joint_ids]
    if finger_tip_bodies is not None:
        tip_body_ids = _ids_from_names(
            mjm, mujoco.mjtObj.mjOBJ_BODY, finger_tip_bodies, "finger-tip body"
        )
        if len(tip_body_ids) != 2:
            raise ValueError("finger_tip_bodies must contain exactly two names")
    else:
        tip_body_ids = [_deepest_descendant(mjm, bid) for bid in joint_body_ids]

    if eef_body is not None:
        eef_bid = _ids_from_names(
            mjm, mujoco.mjtObj.mjOBJ_BODY, [eef_body], "end-effector body"
        )[0]
    else:
        eef_candidates = [
            bid for bid in range(mjm.nbody)
            if "eef" in _name(mjm, mujoco.mjtObj.mjOBJ_BODY, bid).lower()
        ]
        eef_bid = (
            eef_candidates[0]
            if len(eef_candidates) == 1
            else _common_ancestor(mjm, joint_body_ids)
        )
    return eef_bid, tip_body_ids, joint_ids


def site_in_box(site_xpos, site_xmat, size, other_pos):
    """Batched transcription of LIBERO `SiteObject.in_box` -- EXACT, not an
    approximation: `In(A, region)` is `region.check_contact(A) and
    region.check_contain(A)`, and a site's `check_contact` is hardcoded True
    ("There is no dynamics for site objects"). So containment is the whole
    predicate, and it is pure geometry.

    Shapes: site_xpos (N,3), site_xmat (N,3,3), size (3,), other_pos (N,3).
    """
    total = np.abs(np.einsum("nij,j->ni", site_xmat, size))
    lb = site_xpos - total
    lb[:, 2] = lb[:, 2] - 0.01            # LIBERO widens the floor by 1 cm
    ub = site_xpos + total
    return np.all(other_pos > lb, axis=1) & np.all(other_pos < ub, axis=1)


def site_under(site_xpos, site_xmat, size, other_pos, other_height=0.10):
    """Batched transcription of LIBERO `SiteObject.under`.

    Two things here look like bugs and are copied deliberately, because LIBERO
    is the authority on success and we are reproducing its verdict, not fixing it:
      * it uses the UNROTATED `self.size` (`np.abs(this_mat @ self.size)` is
        commented out in the source) even though `in_box` right above it uses the
        rotated one;
      * it maps the world-frame delta with `mat @ delta` rather than `mat.T @
        delta`, which is only the same thing for axis-aligned sites.
    Deviating here would make our reward disagree with the checker precisely on
    rotated regions.

    ⚠️ INCOMPLETE: LIBERO's `On` is `under(...) AND contact(parent, A)`. Contact
    is not evaluated, so this is an over-approximation (an object hovering within
    the 10 cm window counts). `in` has no such gap.
    """
    delta = np.einsum("nij,nj->ni", site_xmat, other_pos - site_xpos)
    z_ok = (size[2] - 0.005 < delta[:, 2]) & (delta[:, 2] < size[2] + other_height)
    xy_ok = np.all(np.abs(delta[:, :2]) < size[:2], axis=1)
    return z_ok & xy_ok


def goal_target_pos(qpos, static_xpos, site_xpos, tgt):
    """(N,3) world position of a resolved goal argument, whatever kind it is."""
    if tgt["ref"] == "site":
        if site_xpos is None:
            raise RuntimeError(
                f"'{tgt['name']}' is a region site; batched site_xpos is required"
            )
        return site_xpos[:, tgt["sid"]]
    if tgt["adr"] is not None:                   # movable: read batched qpos
        return qpos[:, tgt["adr"]:tgt["adr"] + 3]
    return static_xpos[tgt["bid"]][None, :]      # static: broadcast


def evaluate_goal_predicates(
    specs, qpos, static_xpos, site_xpos=None, site_xmat=None,
    contact_world=None, contact_geom=None, success_z_min: float = 0.0,
):
    """Conjunction over a task's goal predicates -> (done, xy, z, articulation).

    Module level on purpose: the CPU-agreement harness
    (`check_reward_agreement.py`) must exercise the SAME code the rollout uses.
    A harness that re-implements the dispatch would be validating a copy, and
    the copy is exactly where a semantic drift would hide.
    """
    N = qpos.shape[0]
    done = np.ones(N, dtype=bool)
    xy_total = np.zeros(N, dtype=np.float32)
    z_total = np.zeros(N, dtype=np.float32)
    art_total = np.zeros(N, dtype=np.float32)

    for s in specs:
        pred = s["pred"]

        if pred in _ARTICULATION_MODE:
            q = qpos[:, s["qadrs"]]                          # (N, njoint)
            gaps = np.stack(
                [_interval_gap(q[:, i], s["accept"]) for i in range(q.shape[1])],
                axis=1,
            )
            inside = gaps <= 0.0
            if s["quantifier"] == "any":
                ok, gap = inside.any(axis=1), gaps.min(axis=1)
            else:
                ok, gap = inside.all(axis=1), gaps.max(axis=1)
            done &= ok
            art_total += gap.astype(np.float32)
            continue

        A = goal_target_pos(qpos, static_xpos, site_xpos, s["tgtA"])
        masks = s.get("contact_masks")
        touch = (
            contact_between(masks, N, contact_world, contact_geom)
            if masks is not None else np.ones(N, dtype=bool)
        )
        if s["tgtB"]["ref"] == "site":
            sid, size = s["tgtB"]["sid"], s["tgtB"]["size"]
            sxp, sxm = site_xpos[:, sid], site_xmat[:, sid]
            hit = (
                site_in_box(sxp, sxm, size, A) if pred == "in"
                else (site_under(sxp, sxm, size, A) & touch)
            )
            # dense terms stay in world frame so they are comparable across
            # predicate kinds; z is measured to the region surface
            xy = np.linalg.norm(A[:, :2] - sxp[:, :2], axis=1)
            dz = A[:, 2] - (sxp[:, 2] + size[2])
        else:
            B = goal_target_pos(qpos, static_xpos, site_xpos, s["tgtB"])
            xy = np.linalg.norm(A[:, :2] - B[:, :2], axis=1)
            dz = A[:, 2] - B[:, 2]
            # LIBERO: `B_z <= A_z and check_contact(A,B) and |dxy| < 0.03`.
            # There is NO upper bound on dz -- the `dz <= 0.02` band this code
            # used until 2026-08-10 was invented to stand in for the missing
            # contact test, and it made every "put X in the bowl" success
            # unreachable (the object rests 40 mm above the bowl's origin):
            # libero_goal t6 scored 0/6 true positives against the checker.
            hit = (xy < s["xy_tol"]) & (dz >= success_z_min) & touch
        done &= hit
        xy_total += xy.astype(np.float32)
        z_total += np.abs(dz).astype(np.float32)

    return done, xy_total, z_total, art_total


def _interval_gap(values, accept):
    """Signed distance from `values` to the accepting interval (0 inside).
    Gives articulation predicates a dense shaping term instead of a bare flag."""
    lo, hi = accept
    below = 0.0 if lo == -np.inf else np.maximum(lo - values, 0.0)
    above = 0.0 if hi == np.inf else np.maximum(values - hi, 0.0)
    return np.asarray(below + above, dtype=np.float32)


_ARTICULATION_MODE = {          # LIBERO's own quantifier per predicate
    "open": ("is_open", "any"),      # any joint open  -> open
    "close": ("is_close", "all"),    # every joint closed -> closed
    "turnon": ("turn_on", "any"),
    "turnoff": ("turn_off", "all"),
}


def _libero_scene(suite: str, task_id: int):
    """Throwaway LIBERO env, used ONLY at setup to read the scene's own
    bookkeeping: which joints a region owns, and which object class governs its
    open/closed thresholds. Nothing here runs in the rollout path."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = ControlEnv(
        bddl_file_name=bddl, use_camera_obs=False, has_offscreen_renderer=False,
        camera_heights=64, camera_widths=64,
    )
    env.reset()
    return env


def _geom_mask(mjm, names):
    """Boolean (ngeom,) mask over a robosuite object's `contact_geoms`."""
    mask = np.zeros(mjm.ngeom, dtype=bool)
    for nm in names:
        gid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, nm)
        if gid >= 0:
            mask[gid] = True
    return mask


def _contact_masks(mjm, env, a_name, b_name):
    """Geom masks for LIBERO's `check_contact(A, B)`, or None if B has no object.

    Taken from the scene's own `contact_geoms` rather than derived from the body
    subtree: a region's contact partner is the WHOLE parent object
    (`flat_stove_1`), while the site hangs off one part of it
    (`flat_stove_1_burner`). A subtree-derived set would be missing the rest of
    the stove, so a bowl resting on the stove top but not on the burner geom
    would read as "no contact" — under-reporting success, the failure mode that
    makes a task unlearnable rather than merely cheatable.
    """
    a_obj, b_obj = env.env.get_object(a_name), env.env.get_object(b_name)
    if a_obj is None or b_obj is None:
        return None
    a_geoms = getattr(a_obj, "contact_geoms", None)
    b_geoms = getattr(b_obj, "contact_geoms", None)
    if not a_geoms or not b_geoms:
        return None
    return _geom_mask(mjm, a_geoms), _geom_mask(mjm, b_geoms)


def contact_between(masks, n_worlds, contact_world, contact_geom):
    """(N,) True where any active contact joins the two geom sets.

    Mirrors robosuite `check_contact`: membership is symmetric in the pair, and
    every entry of the active contact list counts (MuJoCo has already filtered by
    margin), so no distance threshold is applied here.
    """
    hit = np.zeros(n_worlds, dtype=bool)
    if masks is None or len(contact_geom) == 0:
        return hit
    mask_a, mask_b = masks
    g0, g1 = contact_geom[:, 0], contact_geom[:, 1]
    joins = (mask_a[g0] & mask_b[g1]) | (mask_a[g1] & mask_b[g0])
    if joins.any():
        np.logical_or.at(hit, contact_world[joins], True)
    return hit


def _articulation_spec(mjm, env, pred, target_name):
    """Resolve open/close/turnon/turnoff into (qpos addresses, accepting interval).

    Mirrors LIBERO exactly on both axes that are easy to get wrong:
      * WHICH joints -- a region site owns joints and defers the threshold to its
        PARENT object (`SiteObjectState.is_open`), whereas a plain object uses its
        own (`BaseObjectState.is_open`).
      * WHICH quantifier -- `is_open`/`turn_on` are ANY-of-joints, while
        `is_close`/`turn_off` are ALL-of-joints. Getting this backwards flips the
        verdict only on multi-joint objects, i.e. it would pass every single-joint
        test and fail late.
    """
    method_name, quantifier = _ARTICULATION_MODE[pred]
    site = env.env.object_sites_dict.get(target_name)
    if site is not None and getattr(site, "joints", None):
        joint_names, owner = list(site.joints), env.env.get_object(site.parent_name)
    else:
        obj = env.env.get_object(target_name)
        joint_names = list(getattr(obj, "joints", None) or []) if obj else []
        owner = obj
    if not joint_names or owner is None or not hasattr(owner, method_name):
        raise KeyError(
            f"'{target_name}' exposes no articulation joints usable for {pred!r} "
            f"(joints={joint_names}, owner={type(owner).__name__ if owner else None})"
        )

    qadrs, ranges = [], []
    for jn in joint_names:
        jid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise KeyError(f"joint '{jn}' of '{target_name}' not in compiled model")
        # int() on both sides: from mujoco 3.13 the pybind enum's __eq__ answers
        # False (not NotImplemented) for a numpy int, so `np.int32 in (enum, enum)`
        # is False for every joint while `np.int32 == enum` still holds.  robosuite
        # 1.4.1 has the identical defect in get_joint_qpos_addr.
        if int(mjm.jnt_type[jid]) not in (
            int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE)
        ):
            raise KeyError(f"joint '{jn}' is not a 1-DoF articulation joint")
        qadrs.append(int(mjm.jnt_qposadr[jid]))
        ranges.append((float(mjm.jnt_range[jid][0]), float(mjm.jnt_range[jid][1])))

    # Scan wider than the joint limits so a half-line threshold reads as unbounded
    # instead of being clipped to the range edge. Widen until the predicate is
    # seen to be true somewhere: an unlimited joint reports range [0, 0], and a
    # window derived from that would miss e.g. Microwave's `qpos < -1.3` entirely
    # -- which surfaces as "predicate unsupported", the quietest possible failure.
    lo = min(r[0] for r in ranges)
    hi = max(r[1] for r in ranges)
    if not hi > lo:
        lo, hi = -np.pi, np.pi
    method = getattr(owner, method_name)
    last = None
    for widen in (1, 4, 16, 64):
        span = widen * max(hi - lo, 1.0)
        try:
            accept = _accepting_interval(method, lo - span, hi + span)
            break
        except ValueError as exc:
            last = exc
    else:
        raise KeyError(
            f"{type(owner).__name__}.{method_name} is never true near "
            f"'{target_name}' joint range [{lo}, {hi}]: {last}"
        )
    return qadrs, accept, quantifier, type(owner).__name__


def resolve_libero_goal(
    mjm, suite: str, task_id: int, success_xy_tol: float = 0.03, libero_env=None
):
    """Parse the task's goal predicates and resolve each argument to a qpos slice,
    a static body, or a region site. Returns a list of predicate specs.

    Supported: `on` (object-on-object, object-on-region), `in` (object-in-region),
    and the articulation family `open` / `close` / `turnon` / `turnoff`.
    """
    from libero.libero import benchmark, get_libero_path
    import libero.libero.envs.bddl_utils as bu

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    parsed = bu.robosuite_parse_problem(bddl)

    env, owns_env = libero_env, False
    specs = []

    def _need_env():
        nonlocal env, owns_env
        if env is None:
            env, owns_env = _libero_scene(suite, task_id), True
        return env

    def _positional(pred, state):
        tgtA, tgtB = _resolve_target(mjm, state[1]), _resolve_target(mjm, state[2])
        if tgtA["ref"] != "body":
            raise KeyError(f"'{state[1]}' must be a body to be placed somewhere")
        spec = {
            "pred": pred, "A": state[1], "B": state[2],
            "tgtA": tgtA, "tgtB": tgtB,
            "adrA": tgtA["adr"], "dadrA": tgtA["dadr"], "bidA": tgtA["bid"],
            "xy_tol": float(success_xy_tol),
        }
        if tgtB["ref"] == "body":
            spec.update({
                "adrB": tgtB["adr"], "dadrB": tgtB["dadr"], "bidB": tgtB["bid"],
                "target_xy_halfextent": _body_xy_halfextent(mjm, tgtB["bid"]),
            })
        else:
            spec.update({
                "adrB": None, "dadrB": None, "bidB": tgtB["parent_bid"],
                "sidB": tgtB["sid"], "sizeB": tgtB["size"],
                "target_xy_halfextent": float(np.max(tgtB["size"][:2])),
            })
        # `on` is `... and check_contact(...)` in LIBERO; `in` against a region is
        # not, because a site's check_contact is hardcoded True.
        spec["contact_masks"] = None
        if pred == "on":
            e = _need_env()
            if tgtB["ref"] == "body":
                partner = state[2]
            else:
                site = e.env.object_sites_dict.get(state[2])
                partner = getattr(site, "parent_name", None)
            # partner may legitimately be absent (a region on the table has no
            # object behind it); LIBERO then drops the contact term entirely
            spec["contact_masks"] = (
                _contact_masks(mjm, e, state[1], partner) if partner else None
            )
        return spec

    try:
        for state in parsed["goal_state"]:
            pred = state[0].lower()
            try:
                if pred in ("on", "in") and len(state) == 3:
                    spec = _positional(pred, state)
                    if pred == "in" and spec["tgtB"]["ref"] != "site":
                        raise KeyError(
                            f"`in` needs a region site as its container, got "
                            f"'{state[2]}' (a body)"
                        )
                    specs.append(spec)
                elif pred in _ARTICULATION_MODE and len(state) == 2:
                    qadrs, accept, quantifier, owner = _articulation_spec(
                        mjm, _need_env(), pred, state[1]
                    )
                    specs.append({
                        "pred": pred, "A": state[1], "B": None,
                        "qadrs": qadrs, "accept": accept,
                        "quantifier": quantifier, "owner_class": owner,
                    })
                else:
                    specs.append({"pred": pred, "raw": state, "unsupported": True})
            except (KeyError, ValueError) as exc:
                # keep the reason: a silent "unsupported" hides whether the
                # predicate is unimplemented or merely failed to resolve here
                specs.append({
                    "pred": pred, "raw": state, "unsupported": True,
                    "reason": f"{type(exc).__name__}: {exc}",
                })
    finally:
        if owns_env and env is not None:
            env.close()
    return specs, task.language


def make_libero_reward_fn(
    mjm, suite: str, task_id: int, *,
    success_bonus: float = 1.0,
    w_xy: float = 1.0,
    w_z: float = 0.5,
    w_articulation: float = 1.0,
    success_xy_tol: float = 0.03,
    success_z_min: float = 0.0,
    success_open_min: float = 0.5,
    w_reach: float = 0.0,
    eef_body: Optional[str] = None,
    finger_tip_bodies: Optional[Sequence[str]] = None,
    gripper_joints: Optional[Sequence[str]] = None,
    allow_partial_goals: bool = False,
    reward_mode: str = "legacy",
    w_grasp: float = 2.0,
    w_lift: float = 3.0,
    w_transport: float = 4.0,
    w_place: float = 5.0,
    lift_height: float = 0.08,
) -> Callable:
    """Build a reward_fn(env)->(reward[N], done[N]) for WarpVecEnv from a LIBERO
    task's goal. Geometric `on(A,B)` approximation over batched object poses.

    reward_mode="legacy" preserves the original negative-distance shaping.
    reward_mode="staged" adds bounded reach, two-finger grasp, lift, transport,
    and placement potentials. It rewards the change in potential, not the raw
    potential every step, so holding a bowl in mid-air cannot farm unbounded
    return. All rollout components read MJWarp's batched state; no CPU MuJoCo
    step or LIBERO environment is called in the rollout path."""
    if reward_mode not in ("legacy", "staged"):
        raise ValueError(f"unknown reward_mode={reward_mode!r}")
    specs, lang = resolve_libero_goal(
        mjm, suite, task_id, success_xy_tol=success_xy_tol
    )
    supported = [s for s in specs if not s.get("unsupported")]
    if not supported:
        raise ValueError(f"no supported goal predicates in {specs}")
    unsupported = [s["raw"] for s in specs if s.get("unsupported")]
    if unsupported and not allow_partial_goals:
        raise NotImplementedError(
            f"unsupported LIBERO goal predicates: {unsupported}; refusing to train "
            "against a partial goal. Implement the predicates or explicitly pass "
            "allow_partial_goals=True for development only."
        )
    if unsupported:
        print(f"[warp_libero_reward] WARNING: unsupported predicates ignored: {unsupported}")

    needs_sites = any(
        s.get("tgtB", {}).get("ref") == "site" for s in supported
    )
    needs_contact = any(s.get("contact_masks") is not None for s in supported)
    # Shaping (reach/grasp/lift/transport) needs a manipulated object and a place
    # to put it, so it keys off the first POSITIONAL predicate. `supported[0]` was
    # fine while `on` was the only predicate; with `open`/`close` in the set it can
    # now be an articulation spec that has no bidA at all.
    positional = [s for s in supported if s["pred"] in ("on", "in")]
    shaping_spec = positional[0] if positional else None

    # static-body positions are constant; precompute from a fresh MjData.
    d0 = mujoco.MjData(mjm); mujoco.mj_forward(mjm, d0)
    static_xpos = d0.xpos.copy()

    # reach term targets object A of the first predicate (the manipulated object).
    reach_eef_bid = reach_tgt_bid = None
    left_tip_bid = right_tip_bid = None
    left_grip_qadr = right_grip_qadr = None
    if (reward_mode == "staged" or w_reach > 0) and shaping_spec is None:
        raise ValueError(
            "shaping needs an object-placement predicate, but this task's goal is "
            f"purely articulation ({[s['pred'] for s in supported]}). Use "
            "reward_mode='legacy' with w_reach=0."
        )
    if reward_mode == "staged":
        reach_eef_bid, (left_tip_bid, right_tip_bid), (left_jid, right_jid) = (
            _resolve_manipulator_parts(
                mjm, eef_body, finger_tip_bodies, gripper_joints
            )
        )
        reach_tgt_bid = shaping_spec["bidA"]
        left_grip_qadr = int(mjm.jnt_qposadr[left_jid])
        right_grip_qadr = int(mjm.jnt_qposadr[right_jid])
        gripper_joint_ids = (left_jid, right_jid)
    elif w_reach > 0:
        reach_eef_bid, _, _ = _resolve_manipulator_parts(
            mjm, eef_body, finger_tip_bodies, gripper_joints
        )
        reach_tgt_bid = shaping_spec["bidA"]

    def _obj_pos(qpos, spec, which, site_xpos=None):
        tgt = spec.get("tgt" + which)
        if tgt is not None and tgt["ref"] == "site":
            if site_xpos is None:
                raise RuntimeError(
                    f"'{tgt['name']}' is a region site; batched site_xpos is "
                    "required to evaluate it"
                )
            return site_xpos[:, tgt["sid"]]
        adr, bid = spec["adr" + which], spec["bid" + which]
        if adr is not None:                      # movable: read batched qpos
            return qpos[:, adr:adr + 3]
        return static_xpos[bid][None, :]         # static: broadcast

    reward_state = {
        "base_height": None,
        "previous_potential": None,
        "grasped": None,
        "lifted": None,
        "transported": None,
        "last_components": None,
    }

    def _snapshot(env):
        state = env.observe(to_host=True)
        qpos, qvel = state["qpos"], state["qvel"]
        xpos = env.body_xpos() if (reach_eef_bid is not None or reward_mode == "staged") else None
        site_xpos = site_xmat = None
        if needs_sites:
            for attr in ("site_xpos", "site_xmat"):
                if not hasattr(env, attr):
                    raise AttributeError(
                        f"this goal targets a region site, but the env has no "
                        f"{attr}(); update WarpVecEnv"
                    )
            site_xpos, site_xmat = env.site_xpos(), env.site_xmat()
        contact_world = contact_geom = None
        if needs_contact:
            if not hasattr(env, "contact_pairs"):
                raise AttributeError(
                    "this goal needs LIBERO's contact term, but the env has no "
                    "contact_pairs(); update WarpVecEnv"
                )
            contact_world, contact_geom = env.contact_pairs()
        return {
            "qpos": qpos, "qvel": qvel, "xpos": xpos,
            "site_xpos": site_xpos, "site_xmat": site_xmat,
            "contact_world": contact_world, "contact_geom": contact_geom,
        }

    def _evaluate_snapshot(snap, base_height=None, stage_state=None):
        qpos, qvel, xpos = snap["qpos"], snap["qvel"], snap["xpos"]
        site_xpos, site_xmat = snap["site_xpos"], snap["site_xmat"]
        N = qpos.shape[0]
        done, xy_total, z_total, art_total = evaluate_goal_predicates(
            supported, qpos, static_xpos, site_xpos, site_xmat,
            snap["contact_world"], snap["contact_geom"],
            success_z_min=success_z_min,
        )

        reach = (
            np.linalg.norm(xpos[:, reach_eef_bid] - xpos[:, reach_tgt_bid], axis=1).astype(np.float32)
            if reach_eef_bid is not None else np.zeros(N, dtype=np.float32)
        )
        components = {
            "xy_distance": xy_total,
            "z_distance": z_total,
            "articulation_gap": art_total,
            "reach_distance": reach,
            "success": done.astype(np.float32),
        }

        if reward_mode == "legacy":
            reward = (
                -w_xy * xy_total - w_z * z_total
                - w_articulation * art_total - w_reach * reach
            )
            potential = reward
        else:
            s = shaping_spec
            A = _obj_pos(qpos, s, "A", site_xpos)
            B = _obj_pos(qpos, s, "B", site_xpos)
            left_d = np.linalg.norm(xpos[:, left_tip_bid] - A, axis=1)
            right_d = np.linalg.norm(xpos[:, right_tip_bid] - A, axis=1)
            tip_d = np.maximum(left_d, right_d).astype(np.float32)
            opening_parts = []
            for jid, qadr in zip(
                gripper_joint_ids, (left_grip_qadr, right_grip_qadr)
            ):
                lo, hi = mjm.jnt_range[jid]
                closed_qpos = lo if abs(lo) <= abs(hi) else hi
                opening_parts.append(
                    np.clip(np.abs(qpos[:, qadr] - closed_qpos) / (hi - lo), 0.0, 1.0)
                )
            open_score = np.mean(opening_parts, axis=0).astype(np.float32)
            closed = 1.0 - open_score
            if base_height is None:
                base_height = A[:, 2]
            lift = np.clip(
                (A[:, 2] - base_height) / lift_height, 0.0, 1.0
            ).astype(np.float32)
            xy = np.linalg.norm(A[:, :2] - B[:, :2], axis=1).astype(np.float32)
            dz = np.abs(A[:, 2] - B[:, 2]).astype(np.float32)

            reach_score = np.exp(-10.0 * reach).astype(np.float32)
            tip_score = np.exp(-20.0 * np.maximum(tip_d - 0.04, 0.0)).astype(np.float32)
            grasp_score = tip_score * closed
            target_xy_score = np.exp(-30.0 * xy).astype(np.float32)
            transport_score = lift * grasp_score * target_xy_score
            place_height_score = np.exp(-80.0 * dz).astype(np.float32)
            place_score = target_xy_score * place_height_score * (0.5 + 0.5 * open_score)
            grasp_trigger = (tip_d < 0.07) & (closed > 0.5)
            grasped = grasp_trigger if stage_state is None else (stage_state["grasped"] | grasp_trigger)
            lift_trigger = grasped & (lift > 0.5)
            lifted = lift_trigger if stage_state is None else (stage_state["lifted"] | lift_trigger)
            transport_trigger = lifted & (xy < success_xy_tol)
            transported = (
                transport_trigger
                if stage_state is None
                else (stage_state["transported"] | transport_trigger)
            )
            done &= transported & (open_score >= success_open_min)
            components["success"] = done.astype(np.float32)

            # Latch completed stages within each episode. This makes the final
            # placed state retain the value earned for grasp/lift/transport,
            # so a high hover cannot dominate a released placement.
            reach_potential = np.maximum(reach_score, grasped.astype(np.float32))
            grasp_potential = np.maximum(grasp_score, grasped.astype(np.float32))
            lift_potential = np.maximum(lift, lifted.astype(np.float32))
            transport_potential = np.maximum(
                transport_score, transported.astype(np.float32)
            )
            potential = (
                w_reach * reach_potential
                + w_grasp * grasp_potential
                + w_lift * lift_potential
                + w_transport * transport_potential
                + w_place * place_score
            ).astype(np.float32)
            reward = potential
            object_speed = np.zeros(N, dtype=np.float32)
            if s["dadrA"] is not None:
                object_speed = np.linalg.norm(
                    qvel[:, s["dadrA"]:s["dadrA"] + 6], axis=1
                ).astype(np.float32)
            components.update({
                "reach_score": reach_score,
                "tip_distance": tip_d,
                "closed_score": closed,
                "grasp_score": grasp_score,
                "lift_score": lift,
                "transport_score": transport_score,
                "target_xy_score": target_xy_score,
                "place_height_score": place_height_score,
                "open_score": open_score,
                "place_score": place_score,
                "object_speed": object_speed,
                "grasped": grasped.astype(np.float32),
                "lifted": lifted.astype(np.float32),
                "transported": transported.astype(np.float32),
            })

        components["potential"] = potential.astype(np.float32)
        return reward.astype(np.float32), done, components

    def _evaluate(env, *, update_state):
        snap = _snapshot(env)
        qpos, site_xpos = snap["qpos"], snap["site_xpos"]
        N = qpos.shape[0]
        if reward_mode == "staged" and (
            reward_state["base_height"] is None
            or reward_state["base_height"].shape != (N,)
        ):
            s = shaping_spec
            reward_state["base_height"] = _obj_pos(
                qpos, s, "A", site_xpos
            )[:, 2].astype(np.float32).copy()
            reward_state["grasped"] = np.zeros(N, dtype=bool)
            reward_state["lifted"] = np.zeros(N, dtype=bool)
            reward_state["transported"] = np.zeros(N, dtype=bool)
        raw_reward, done, components = _evaluate_snapshot(
            snap, reward_state["base_height"], reward_state
        )
        if reward_mode == "staged":
            potential = components["potential"]
            previous = reward_state["previous_potential"]
            if previous is None or previous.shape != (N,):
                previous = potential.copy()
            potential_delta = potential - previous
            reward = potential_delta + success_bonus * done.astype(np.float32)
            components["potential_delta"] = potential_delta.astype(np.float32)
            if update_state:
                reward_state["previous_potential"] = potential.copy()
                for key in ("grasped", "lifted", "transported"):
                    reward_state[key] = components[key].astype(bool)
        else:
            reward = raw_reward + success_bonus * done.astype(np.float32)
        reward = reward.astype(np.float32)
        components["reward"] = reward
        if update_state:
            reward_state["last_components"] = components
        return reward, done, components

    def reward_fn(env):
        reward, done, _ = _evaluate(env, update_state=True)
        return reward, done

    def reset(env, indices=None):
        if reward_mode != "staged":
            return
        snap = _snapshot(env)
        qpos, site_xpos = snap["qpos"], snap["site_xpos"]
        N = qpos.shape[0]
        idx = np.arange(N) if indices is None else np.asarray(indices, dtype=np.int64).ravel()
        if reward_state["base_height"] is None or reward_state["base_height"].shape != (N,):
            reward_state["base_height"] = np.zeros(N, dtype=np.float32)
            reward_state["previous_potential"] = np.zeros(N, dtype=np.float32)
            reward_state["grasped"] = np.zeros(N, dtype=bool)
            reward_state["lifted"] = np.zeros(N, dtype=bool)
            reward_state["transported"] = np.zeros(N, dtype=bool)
        s = shaping_spec
        A = _obj_pos(qpos, s, "A", site_xpos)
        reward_state["base_height"][idx] = A[idx, 2]
        for key in ("grasped", "lifted", "transported"):
            reward_state[key][idx] = False
        _, _, components = _evaluate_snapshot(
            snap, reward_state["base_height"], reward_state
        )
        reward_state["previous_potential"][idx] = components["potential"][idx]
        reward_state["last_components"] = components

    def state_dict():
        return {
            key: None if reward_state[key] is None else reward_state[key].copy()
            for key in (
                "base_height", "previous_potential", "grasped", "lifted", "transported"
            )
        }

    def load_state_dict(state):
        for key in (
            "base_height", "previous_potential", "grasped", "lifted", "transported"
        ):
            value = state.get(key)
            dtype = bool if key in ("grasped", "lifted", "transported") else np.float32
            reward_state[key] = None if value is None else np.asarray(value, dtype=dtype).copy()

    reward_fn.language = lang
    reward_fn.specs = supported
    reward_fn.components = lambda env: _evaluate(env, update_state=False)[2]
    reward_fn.reset = reset
    reward_fn.state_dict = state_dict
    reward_fn.load_state_dict = load_state_dict
    reward_fn.last_components = lambda: reward_state["last_components"]
    reward_fn.reward_mode = reward_mode
    return reward_fn


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _modpath import setup as _modpath_setup; _modpath_setup()
    from warp_vec_env import WarpVecEnv, libero_model_and_inits

    suite, task_id = "libero_spatial", 0
    mjm, inits, task, xml = libero_model_and_inits(suite, task_id)
    rfn = make_libero_reward_fn(mjm, suite, task_id)
    print(f"task: {rfn.language}")
    print(f"goal specs: {[(s['pred'], s['A'], s['B'], round(s['xy_tol'],3)) for s in rfn.specs]}")

    env = WarpVecEnv(mjm, 4, init_states=inits, reward_fn=rfn,
                     nconmax_per_world=256, njmax_per_world=512,
        substeps=1,  # predicate evaluation only; never steps
    )
    env.reset(randomize=False)
    _, r, done, _ = env.step(np.zeros((4, mjm.nu), dtype=np.float32))
    print(f"at start (bowl NOT on plate): success={done.tolist()} reward={np.round(r,3).tolist()}")

    # manually teleport the bowl onto the plate in all worlds -> success should flip True
    s = rfn.specs[0]
    q = env.observe(to_host=True)["qpos"].copy()
    q[:, s["adrA"]:s["adrA"]+2] = q[:, s["adrB"]:s["adrB"]+2]   # bowl xy := plate xy
    q[:, s["adrA"]+2] = q[:, s["adrB"]+2] + 0.01                # just above plate
    env.set_state(q)
    _, r, done, _ = env.step(np.zeros((4, mjm.nu), dtype=np.float32))
    print(f"after placing bowl on plate: success={done.tolist()} reward={np.round(r,3).tolist()}")
