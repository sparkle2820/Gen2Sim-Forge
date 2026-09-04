#!/usr/bin/env python3
"""Anything that writes state into a robosuite env must not read it back
through ``_get_observations()``.

robosuite's observable layer caches sensor values on its own sampling schedule.
Writing ``sim.data.qpos`` and calling ``sim.forward()`` updates the physics --
``sim.data.site_xpos`` moves immediately -- but the cached observation does not
become invalid, and nothing raises.  Measured 2026-08-27 on ``libero_10/0``:

    alphabet_soup_1_main raised by 0.20 m, then

        _get_observations()["agentview_image"]   changed by MAE 0.0000
        sim.render(camera_name="agentview")      changed by MAE 0.5927

    qpos written from a MJWarp state, then

        sim.data.site_xpos["gripper0_grip_site"]   [-0.0375, -0.0054, 0.7130]
        _get_observations()["robot0_eef_pos"]      [-0.0585,  0.0000, 0.6813]

The first reading agreed with MJWarp's proprio to five decimals; the second was
the env's untouched reset pose.

This cost two probes.  A "MJWarp physics + CPU rendering" arm built to decide
whether the domain gap is visual fed the policy the reset frame for all 528
steps of every episode and scored 0/10 -- a clean, plausible number for
"rendering is not the cause", produced by never having swapped the renderer at
all.  A single-frame action comparison built on the same call reported an image
MAE of 12.32 between the engines when the two images were of *different states*.

The pattern is this repo's recurring one: the value is stale, not missing.
Nothing is None, nothing raises, and the number looks reasonable.  So the guard
has to be an assertion that the observation *responded to the write*.

Real LIBERO, no mocks: the thing under test is a caching behaviour inside
robosuite, and a mock of robosuite would have exactly the cache we are trying
to catch removed.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("libero")
pytest.importorskip("robosuite")
mujoco = pytest.importorskip("mujoco")

os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")

SUITE, TASK, RES = "libero_10", 0, 128

# A 20 cm lift is far larger than any rendering noise and unmistakable on camera.
LIFT_M = 0.20
# Below this the image did not respond to the write at all.
RESPONSE_MAE = 0.01


@pytest.fixture(scope="module")
def env():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[SUITE]().get_task(TASK)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    handle = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES)
    handle.reset()
    yield handle
    try:
        handle.close()
    except Exception:
        pass


def _lift_first_free_body(env) -> str:
    model = env.env.sim.model._model
    for body in range(model.nbody):
        adr = model.body_jntadr[body]
        if adr < 0 or int(model.jnt_type[adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        env.env.sim.data.qpos[model.jnt_qposadr[adr] + 2] += LIFT_M
        env.env.sim.forward()
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
    raise AssertionError("no free body to move")


def test_get_observations_images_are_stale_after_a_state_write(env):
    """Pin the defect itself, so the guard below cannot pass for the wrong reason."""
    before = np.asarray(env.env._get_observations()["agentview_image"], dtype=np.float64)
    _lift_first_free_body(env)
    after = np.asarray(env.env._get_observations()["agentview_image"], dtype=np.float64)
    assert np.abs(after - before).mean() < RESPONSE_MAE, (
        "robosuite's cached observation now responds to a direct qpos write. "
        "That is good news, but the probes were written around the old "
        "behaviour -- recheck them before deleting this test."
    )


def test_sim_render_does_respond_to_a_state_write(env):
    """The sanctioned call. Every state-writing probe must use this one."""
    kwargs = dict(camera_name="agentview", width=RES, height=RES)
    before = np.asarray(env.env.sim.render(**kwargs), dtype=np.float64)
    name = _lift_first_free_body(env)
    after = np.asarray(env.env.sim.render(**kwargs), dtype=np.float64)
    delta = np.abs(after - before).mean()
    assert delta > RESPONSE_MAE, (
        f"lifting {name} by {LIFT_M} m changed sim.render() by only MAE {delta:.4f}; "
        "if even the direct render is stale, no CPU-side comparison in this repo "
        "is trustworthy"
    )


def test_proprio_read_through_sim_data_tracks_the_write(env):
    """The same failure on the proprio path, which is what exposed it."""
    model = env.env.sim.model._model
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
    assert site >= 0, "gripper0_grip_site is the site MJWarp's proprio reads"

    direct_before = np.array(env.env.sim.data._data.site_xpos[site], dtype=np.float64)
    cached_before = np.asarray(env.env._get_observations()["robot0_eef_pos"], dtype=np.float64)

    # Bend a shoulder joint: unambiguously moves the end effector.
    env.env.sim.data.qpos[1] += 0.15
    env.env.sim.forward()

    direct_after = np.array(env.env.sim.data._data.site_xpos[site], dtype=np.float64)
    cached_after = np.asarray(env.env._get_observations()["robot0_eef_pos"], dtype=np.float64)

    assert np.abs(direct_after - direct_before).max() > 0.01, (
        "site_xpos did not move after a joint write; the write itself failed"
    )
    assert np.abs(cached_after - cached_before).max() < 1e-6, (
        "the cached proprio now tracks the write -- recheck the probes that were "
        "written around it being stale"
    )
