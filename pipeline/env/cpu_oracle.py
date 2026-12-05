#!/usr/bin/env python3
"""CPU MuJoCo as an explicit adapter, not eleven private copies.

`CONTEXT.md` gives MuJoCo the role of judge: a claim about policy capability
means CPU-strict success and no other measurement. That role was implemented
eleven times -- `OffScreenRenderEnv(...)` open-coded in eleven files -- behind
four near-identical private factories (`make_cpu_env`, `make_cpu_checker` x2,
`make_cpu_renderer`).

## Why this is the first step of the backend seam, before Newton

One adapter is a hypothetical seam; two make it real. MJWarp and CPU MuJoCo are
already two implementations of the same role, so the seam exists in fact and
just has no interface. Lifting the CPU side first tests that interface against a
**known answer** -- we know roughly how far the two engines should agree, and
`docs/05` records the numbers. Validating a new interface against a new backend
would be debugging two unknowns at once.

## The drift this consolidation found

The three semantic-oracle copies looked identical. Their ASTs are not:

    diagnose_cpu_mjwarp_trajectory.make_cpu_env  vs
    flow_mjwarp_frozen_eval.make_cpu_checker       -- variable names only

    flow_mjwarp_frozen_eval.make_cpu_checker     vs
    test_warp_torque_osc_libero.make_cpu_checker   -- the TEST copy is missing
                                                      `ignore_done=True`

The second one is behavioural: the test's oracle terminates on `done` and
production's does not, so that test has been validating against a reference
configured differently from the one production uses. Nobody chose that; it is
what a fourth copy does after a while.

⚠️ That difference is **preserved** here rather than quietly fixed. Which
behaviour the test wants is a question about the test, and silently changing it
under the banner of a refactor would be a behaviour change wearing a cleanup's
clothes. It is now passed explicitly, so it is visible.

## Two roles, deliberately not one env

    semantic_oracle  ControlEnv, no cameras, no renderer -- success and physics
    render_oracle    OffScreenRenderEnv with cameras     -- images

They are separated because the semantic role must not pay for rendering: it is
the judge, it runs often, and `has_offscreen_renderer=False` is what keeps it
affordable. Merging them would make every success check allocate a framebuffer.
"""
from __future__ import annotations

import os
from typing import Any, Optional

# The default the production paths use. Named rather than repeated so a change
# is one edit, and so the one caller that differs has to say so.
DEFAULT_CONTROLLER = "OSC_POSE"


def bddl_path(task) -> str:
    """Where LIBERO keeps the task definition. Open-coded in all eleven sites."""
    from libero.libero import get_libero_path
    return os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)


def semantic_oracle(task, *, control_freq: float, seed: int,
                    ignore_done: bool = True,
                    controller: str = DEFAULT_CONTROLLER):
    """The judge: physics and `_check_success`, no rendering.

    `ignore_done` defaults to the production setting. The one caller that wants
    the other behaviour must now say so at the call site instead of arriving
    there by having been copied earlier.
    """
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(
        bddl_file_name=bddl_path(task),
        controller=controller,
        control_freq=control_freq,
        use_camera_obs=False,
        has_offscreen_renderer=False,
        ignore_done=ignore_done,
    )
    env.seed(seed)
    env.reset()
    return env


def render_oracle(task, *, resolution: int, model_xml: Optional[str] = None,
                  seed: Optional[int] = None, depth: bool = False):
    """The image reference: cameras on.

    `model_xml` re-compiles the scene from an explicit XML, which is how a
    candidate asset is swapped in. Passing it goes through
    `reset_from_xml_string`, so the returned env is NOT the stock task.
    """
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path(task),
        camera_heights=resolution,
        camera_widths=resolution,
        # Off by default: depth costs a second render pass, and the judge does
        # not need it. Cross-engine geometry checks do -- depth isolates pose
        # and geometry from lighting, which RGB cannot.
        camera_depths=depth,
    )
    if seed is not None:
        env.seed(seed)
    if model_xml is not None:
        env.reset_from_xml_string(model_xml)
    return env


def raw_state(env) -> tuple:
    """`(qpos, qvel)` copies from either oracle.

    Reaching through `env.sim.data` is done in four separate files; each one
    knows the same three levels of attribute access, and each would need editing
    if robosuite moved them.
    """
    import numpy as np
    d = env.sim.data
    return (np.array(d.qpos, dtype=np.float64),
            np.array(d.qvel, dtype=np.float64))


def check_success(env) -> bool:
    """The judge's verdict.

    Wrapped because `_check_success` is a PRIVATE robosuite method reached
    through two levels of wrapper. `CONTEXT.md` makes it the authority for
    CPU-strict 成功率, so the one place that name appears should be here.
    """
    inner = getattr(env, "env", env)
    return bool(inner._check_success())
