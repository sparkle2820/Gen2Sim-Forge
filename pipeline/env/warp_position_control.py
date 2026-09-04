#!/usr/bin/env python3
"""
Convert a LIBERO/robosuite model's torque (motor) actuators into PD POSITION
servos, in-place on the compiled mujoco.MjModel (no XML surgery).

Why: raw joint-torque control is a very hard RL exploration problem. Position
control (policy commands joint-angle targets, a PD loop drives them) is far more
sample-efficient and is the standard action space for GPU-parallel manipulation
RL. The action space then becomes normalized joint targets (scaled to each
joint's range), not torques.

A mujoco `position` actuator is: gaintype=FIXED (gainprm[0]=kp),
biastype=AFFINE (biasprm=[0, -kp, -kv]) → force = kp*(ctrl - qpos) - kv*qvel.
We just stamp those onto the existing motor actuators and set ctrlrange to the
actuated joint's range. Verified stable in mujoco_warp (kp=100, kv=10).
"""
import numpy as np
import mujoco


def make_position_actuators(
    mjm: "mujoco.MjModel",
    kp: float = 100.0,
    kv: float = 10.0,
    *,
    preserve_existing: bool = True,
):
    """Turn joint actuators into PD position servos in place.

    Existing position servos are preserved by default. LIBERO's arm uses torque
    motors while its two-finger gripper already uses much stiffer position
    actuators; overwriting both with one gain silently weakens grasping.
    """
    FIXED = int(mujoco.mjtGain.mjGAIN_FIXED)
    AFFINE = int(mujoco.mjtBias.mjBIAS_AFFINE)
    for a in range(mjm.nu):
        jid = int(mjm.actuator_trnid[a, 0])
        if jid < 0:
            raise ValueError(
                "position conversion requires joint transmissions; "
                f"actuator {a} has trnid={jid}"
            )
        existing_kp = float(mjm.actuator_gainprm[a, 0])
        already_position = (
            int(mjm.actuator_gaintype[a]) == FIXED
            and int(mjm.actuator_biastype[a]) == AFFINE
            and existing_kp > 0
            and np.isclose(mjm.actuator_biasprm[a, 0], 0.0)
            and np.isclose(mjm.actuator_biasprm[a, 1], -existing_kp)
            and mjm.actuator_biasprm[a, 2] <= 0
        )
        if not (preserve_existing and already_position):
            mjm.actuator_gaintype[a] = FIXED
            mjm.actuator_gainprm[a, :3] = [kp, 0.0, 0.0]
            mjm.actuator_biastype[a] = AFFINE
            mjm.actuator_biasprm[a, :3] = [0.0, -kp, -kv]
        # ctrl is now a joint-angle target → clamp to the joint's range of motion.
        if mjm.jnt_limited[jid]:
            mjm.actuator_ctrlrange[a] = mjm.jnt_range[jid]
            mjm.actuator_ctrllimited[a] = 1
    return mjm
