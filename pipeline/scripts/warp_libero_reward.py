#!/usr/bin/env python3
"""
Batched reward / success for LIBERO tasks on WarpVecEnv.

LIBERO's own success (`_check_success`) evaluates the BDDL goal predicates via
contact + containment checks on a single robosuite env — inherently per-env and
CPU-bound. For GPU-parallel RL we instead evaluate a GEOMETRIC approximation of
the goal predicates over the batched object poses (read from the batched qpos of
each object's free joint), so reward for all N worlds is one cheap vectorized op.

Supported goal predicate: `on(A, B)` (the libero_spatial "place A on B" family).
Success ≈ A is horizontally within B's footprint and resting at ~B's height
(not lifted away, not knocked off). A dense shaping term (negative horizontal
distance + height error) is added so the signal is learnable.

This is an APPROXIMATION of LIBERO's contact-based check (good for training). For
final task-success numbers, evaluate with the original robosuite LIBERO env.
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


def resolve_libero_goal(mjm, suite: str, task_id: int, success_xy_tol: float = 0.03):
    """Parse the task's goal predicates and resolve each object to a qpos slice /
    static body position. Returns a list of predicate specs."""
    from libero.libero import benchmark, get_libero_path
    import libero.libero.envs.bddl_utils as bu

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    parsed = bu.robosuite_parse_problem(bddl)

    specs = []
    for state in parsed["goal_state"]:
        pred = state[0].lower()
        if pred == "on" and len(state) == 3:
            (adrA, dadrA, bidA), (adrB, dadrB, bidB) = (
                _free_joint_info(mjm, state[1]),
                _free_joint_info(mjm, state[2]),
            )
            specs.append({
                "pred": "on", "A": state[1], "B": state[2],
                "adrA": adrA, "dadrA": dadrA, "bidA": bidA,
                "adrB": adrB, "dadrB": dadrB, "bidB": bidB,
                # LIBERO's object-on-object predicate uses a 3 cm center-distance
                # gate plus contact. Contact is not reproduced here, so keep the
                # geometric gate at the same width rather than the full footprint.
                "xy_tol": float(success_xy_tol),
                "target_xy_halfextent": _body_xy_halfextent(mjm, bidB),
            })
        else:
            specs.append({"pred": pred, "raw": state, "unsupported": True})
    return specs, task.language


def make_libero_reward_fn(
    mjm, suite: str, task_id: int, *,
    success_bonus: float = 1.0,
    w_xy: float = 1.0,
    w_z: float = 0.5,
    success_xy_tol: float = 0.03,
    success_z_min: float = -0.005,
    success_z_max: float = 0.02,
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

    # static-body positions are constant; precompute from a fresh MjData.
    d0 = mujoco.MjData(mjm); mujoco.mj_forward(mjm, d0)
    static_xpos = d0.xpos.copy()

    # reach term targets object A of the first predicate (the manipulated object).
    reach_eef_bid = reach_tgt_bid = None
    left_tip_bid = right_tip_bid = None
    left_grip_qadr = right_grip_qadr = None
    if reward_mode == "staged":
        reach_eef_bid, (left_tip_bid, right_tip_bid), (left_jid, right_jid) = (
            _resolve_manipulator_parts(
                mjm, eef_body, finger_tip_bodies, gripper_joints
            )
        )
        reach_tgt_bid = supported[0]["bidA"]
        left_grip_qadr = int(mjm.jnt_qposadr[left_jid])
        right_grip_qadr = int(mjm.jnt_qposadr[right_jid])
        gripper_joint_ids = (left_jid, right_jid)
    elif w_reach > 0:
        reach_eef_bid, _, _ = _resolve_manipulator_parts(
            mjm, eef_body, finger_tip_bodies, gripper_joints
        )
        reach_tgt_bid = supported[0]["bidA"]

    def _obj_pos(qpos, spec, which):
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
        return qpos, qvel, xpos

    def _evaluate_snapshot(qpos, qvel, xpos, base_height=None, stage_state=None):
        N = qpos.shape[0]
        done = np.ones(N, dtype=bool)
        xy_total = np.zeros(N, dtype=np.float32)
        z_total = np.zeros(N, dtype=np.float32)
        for s in supported:                              # conjunction over predicates
            A = _obj_pos(qpos, s, "A")
            B = _obj_pos(qpos, s, "B")
            xy = np.linalg.norm(A[:, :2] - B[:, :2], axis=1)
            dz = A[:, 2] - B[:, 2]
            on = (
                (xy < s["xy_tol"])
                & (dz >= success_z_min)
                & (dz <= success_z_max)
            )
            done &= on
            xy_total += xy.astype(np.float32)
            z_total += np.abs(dz).astype(np.float32)

        reach = (
            np.linalg.norm(xpos[:, reach_eef_bid] - xpos[:, reach_tgt_bid], axis=1).astype(np.float32)
            if reach_eef_bid is not None else np.zeros(N, dtype=np.float32)
        )
        components = {
            "xy_distance": xy_total,
            "z_distance": z_total,
            "reach_distance": reach,
            "success": done.astype(np.float32),
        }

        if reward_mode == "legacy":
            reward = -w_xy * xy_total - w_z * z_total - w_reach * reach
            potential = reward
        else:
            s = supported[0]
            A = _obj_pos(qpos, s, "A")
            B = _obj_pos(qpos, s, "B")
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
        qpos, qvel, xpos = _snapshot(env)
        N = qpos.shape[0]
        if reward_mode == "staged" and (
            reward_state["base_height"] is None
            or reward_state["base_height"].shape != (N,)
        ):
            s = supported[0]
            reward_state["base_height"] = _obj_pos(qpos, s, "A")[:, 2].astype(np.float32).copy()
            reward_state["grasped"] = np.zeros(N, dtype=bool)
            reward_state["lifted"] = np.zeros(N, dtype=bool)
            reward_state["transported"] = np.zeros(N, dtype=bool)
        raw_reward, done, components = _evaluate_snapshot(
            qpos, qvel, xpos, reward_state["base_height"], reward_state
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
        qpos, qvel, xpos = _snapshot(env)
        N = qpos.shape[0]
        idx = np.arange(N) if indices is None else np.asarray(indices, dtype=np.int64).ravel()
        if reward_state["base_height"] is None or reward_state["base_height"].shape != (N,):
            reward_state["base_height"] = np.zeros(N, dtype=np.float32)
            reward_state["previous_potential"] = np.zeros(N, dtype=np.float32)
            reward_state["grasped"] = np.zeros(N, dtype=bool)
            reward_state["lifted"] = np.zeros(N, dtype=bool)
            reward_state["transported"] = np.zeros(N, dtype=bool)
        s = supported[0]
        A = _obj_pos(qpos, s, "A")
        reward_state["base_height"][idx] = A[idx, 2]
        for key in ("grasped", "lifted", "transported"):
            reward_state[key][idx] = False
        _, _, components = _evaluate_snapshot(
            qpos, qvel, xpos, reward_state["base_height"], reward_state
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
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from warp_vec_env import WarpVecEnv, libero_model_and_inits

    suite, task_id = "libero_spatial", 0
    mjm, inits, task, xml = libero_model_and_inits(suite, task_id)
    rfn = make_libero_reward_fn(mjm, suite, task_id)
    print(f"task: {rfn.language}")
    print(f"goal specs: {[(s['pred'], s['A'], s['B'], round(s['xy_tol'],3)) for s in rfn.specs]}")

    env = WarpVecEnv(mjm, 4, init_states=inits, reward_fn=rfn,
                     nconmax_per_world=256, njmax_per_world=512)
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
