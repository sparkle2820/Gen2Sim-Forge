#!/usr/bin/env python3
"""The MJWarp model must be the same physical problem as the CPU oracle's.

This pins the one thing that silently diverged for an unknown length of time:
`libero_model_and_inits` used to build its `MjModel` with
`get_xml()` + `from_xml_string()`.  That round trip goes through
`mj_saveLastXML`, which drops the compiler's `inertiagrouprange`; recompiling
without it derives body inertia from EVERY geom group -- visual meshes included
-- instead of only the collision group.  Measured 2026-08-26:

    libero_10/6 (LIVING_ROOM)   53.63 kg -> 96.84 kg   (1.81x)
    libero_10/2 (KITCHEN)      358.21 kg -> 426.93 kg  (1.19x)

Nothing raised, nothing logged, and every other model field matched.  A
1.8x-heavier scene is a different manipulation problem, so every MJWarp-vs-CPU
number produced under it compared two different physics, not two engines.

The oracle here is `OffScreenRenderEnv` because that is the env the CPU
evaluation actually runs (`vla_adapter.rollout._make_libero_env`).  Comparing
against a freshly compiled model would only prove the round trip is
self-consistent -- which it is, and which is exactly why this was invisible.

Real LIBERO, real MuJoCo, no mocks: mocking the compiler away would remove the
only thing under test.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
pytest.importorskip("libero")
pytest.importorskip("mujoco")

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")

# One LIVING_ROOM task (worst measured inflation) and one KITCHEN task.
CASES = [("libero_10", 6), ("libero_10", 2)]


def _oracle_model(suite: str, task_id: int):
    """The model the CPU evaluation runs against."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=64, camera_widths=64
    )
    try:
        model = env.env.sim.model._model
        return (
            np.array(model.body_mass, copy=True),
            np.array(model.body_inertia, copy=True),
        )
    finally:
        env.close()


@pytest.mark.parametrize("suite,task_id", CASES)
def test_mjwarp_model_masses_match_the_cpu_oracle(suite, task_id):
    from warp_vec_env import libero_model_and_inits

    want_mass, want_inertia = _oracle_model(suite, task_id)
    mjm, _inits, _task, _xml = libero_model_and_inits(suite, task_id)

    assert mjm.body_mass.shape == want_mass.shape
    # Exact: both come from the same compiler on the same BDDL. Any tolerance
    # here would let a 1.8x inflation through on the small-mass bodies while
    # the assertion still passed on the heavy ones.
    np.testing.assert_allclose(
        mjm.body_mass, want_mass, rtol=0, atol=0,
        err_msg=(
            f"{suite}/{task_id}: MJWarp body masses differ from the CPU oracle "
            f"(sum {float(np.sum(mjm.body_mass)):.4f} vs "
            f"{float(np.sum(want_mass)):.4f}). If this fires after a change to "
            f"libero_model_and_inits, check whether the model went back through "
            f"an XML round trip -- that drops inertiagrouprange."
        ),
    )
    np.testing.assert_allclose(mjm.body_inertia, want_inertia, rtol=0, atol=0)


@pytest.mark.parametrize("suite,task_id", CASES)
def test_xml_round_trip_still_inflates_mass(suite, task_id):
    """Pin the defect itself, so the test above cannot pass for the wrong reason.

    If a future MuJoCo preserves `inertiagrouprange` across `mj_saveLastXML`,
    this test fails and the comment above should be revisited -- but the fix
    (never source the model from XML) stays correct either way.
    """
    import mujoco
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
    try:
        env.seed(0)
        env.reset()
        xml = env.sim.model.get_xml()
        compiled_mass = float(np.sum(env.sim.model._model.body_mass))
    finally:
        env.close()

    assert "inertiagrouprange" not in xml, (
        "mj_saveLastXML now preserves inertiagrouprange; the round trip may no "
        "longer inflate mass, but the model must still not be sourced from XML"
    )
    round_tripped = float(
        np.sum(mujoco.MjModel.from_xml_string(xml).body_mass)
    )
    assert round_tripped > compiled_mass * 1.05, (
        f"expected the XML round trip to inflate mass, got "
        f"{round_tripped:.4f} vs compiled {compiled_mass:.4f}"
    )
