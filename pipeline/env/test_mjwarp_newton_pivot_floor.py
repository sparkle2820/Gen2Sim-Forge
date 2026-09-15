#!/usr/bin/env python3
"""Contracts for the MJWarp NEWTON pivot-floor installation seam.

These tests intentionally use the real installed MJWarp package.  A fake
solver cannot tell us whether the source anchors still identify the kernel that
Warp compiles, which is exactly the silent-no-op failure this module refuses.
The long contact-rich RED/GREEN and locality tests live in the LXC qualification
protocol; this file pins the cheap fail-closed checks on every checkout.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")

import warp as wp  # noqa: E402

import mjwarp_newton_pivot_floor as pivot_floor  # noqa: E402
from mujoco_warp._src.block_cholesky import (  # noqa: E402
    create_blocked_cholesky_augmented_factorize_solve_func as stock_factory,
)
from mujoco_warp._src.solver import (  # noqa: E402
    _update_gradient_cholesky as stock_small_nv_factory,
)
from mujoco_warp._src import block_cholesky  # noqa: E402
from mujoco_warp._src import solver  # noqa: E402


def _installed_blocked_factory():
    """The private factory both public wrappers funnel through in 3.13.

    The guard replaces this one attribute, so it is also where an install
    has to become visible.
    """
    return getattr(block_cholesky, pivot_floor._BLOCKED_PRIVATE_FACTORY)


_BLOCK = 16
_MATRIX = 64
_ACTIVE = 57

# LIBERO's smaller-DOF task models that exposed the nv<=32 gap: t3 (nv=24)
# and t8 / the light+episode-cap routing tests (nv=22). Both are captured
# here as the real integration dims, not round numbers, so the kernel-level
# gate below pins exactly what the fail-closed check used to reject.
_SMALL_NV_DIMS = (24, 22)


@wp.kernel(module="unique", enable_backward=False)
def _stock_augmented_kernel(
    h: wp.array3d[float],
    b: wp.array3d[float],
    u: wp.array3d[float],
    x: wp.array3d[float],
):
    world = wp.tid()
    wp.static(stock_factory(_BLOCK, _MATRIX))(
        h[world], b[world], _MATRIX, u[world], x[world]
    )


@wp.kernel(module="unique", enable_backward=False)
def _guarded_augmented_kernel(
    h: wp.array3d[float],
    b: wp.array3d[float],
    u: wp.array3d[float],
    x: wp.array3d[float],
):
    world = wp.tid()
    # (False, 0) is what 3.13's plain public wrapper passes; the Newton
    # wrapper's (True, vector_size) tail is exercised by the closed loop.
    wp.static(pivot_floor.create_floored_blocked_factorize_solve_func(
        _BLOCK, _MATRIX, False, 0
    ))(h[world], b[world], _MATRIX, u[world], x[world])


def test_qualified_source_anchors_still_reach_the_blocked_newton_kernel():
    """An upstream edit must produce a refusal, never an apparent install.

    When another test already installed this exact module, the replacement
    identity is stronger evidence than rechecking markers on the replacement's
    own source.
    """
    if pivot_floor.status()["blocked_installed"]:
        assert (
            _installed_blocked_factory()
            is pivot_floor.create_floored_blocked_factorize_solve_func
        )
    else:
        pivot_floor._assert_supported_source(solver)


def test_qualified_source_anchors_still_reach_the_small_nv_newton_kernel():
    """Same discipline as the blocked gate, for the nv<=32 single-tile path.

    ``solver._update_gradient_cholesky`` is the exact function 3.13
    dispatches for LIBERO's smaller-DOF task models (t3 nv=24, t8 nv=22,
    among others in the 1..32 range). An upstream edit here must also
    produce a refusal, never an apparent install.
    """
    if pivot_floor.status()["small_nv_installed"]:
        assert (
            solver._update_gradient_cholesky
            is pivot_floor.create_floored_small_nv_cholesky_func
        )
    else:
        pivot_floor._assert_supported_small_nv_source(solver)


def test_boundary_nv_32_and_below_now_installs_the_small_nv_guard():
    """The nv<=32 path used to be fail-closed; it is now qualified and guarded.

    ``E_NEWTON_PIVOT_FLOOR_UNSUPPORTED_NV`` protected against silently
    calling an *unverified* path "protected". Once verified (real CUDA
    kernel evidence: the nv<=32 path shares the blocked path's exact
    non-finite-pivot defect -- see the module docstring and
    ``small_nv_qualification/`` notes), refusing it forever would just be a
    permanent regression on every LIBERO task with nv<=32. This pins that
    nv=32 itself -- the stock dispatch boundary (``m.nv <= 32``) -- now
    installs cleanly instead of raising.
    """
    result = pivot_floor.install_for_model(SimpleNamespace(nv=32))
    assert result["status"] == "ACTIVE"
    assert result["path"] == "small_nv_unblocked"
    assert result["nv"] == 32
    assert result["tile_size"] == 32
    assert (
        solver._update_gradient_cholesky
        is pivot_floor.create_floored_small_nv_cholesky_func
    )


def test_install_for_model_rejects_a_dofless_model():
    """Zero (or negative) nv has no Newton direction to solve for; refuse it."""
    with pytest.raises(RuntimeError, match="E_NEWTON_PIVOT_FLOOR_INVALID_NV"):
        pivot_floor.install_for_model(SimpleNamespace(nv=0))


def test_install_is_idempotent_and_reports_the_path_the_model_will_use():
    """Forty task models share a process; later installs must remain explicit."""
    first = pivot_floor.install_for_model(SimpleNamespace(nv=57))
    second = pivot_floor.install_for_model(SimpleNamespace(nv=39))
    assert first["status"] == second["status"] == "ACTIVE"
    assert second["new_install"] is False
    assert first["nv_pad"] == 64
    assert second["nv_pad"] == 48
    assert first["path"] == second["path"] == "blocked"
    assert (
        _installed_blocked_factory()
        is pivot_floor.create_floored_blocked_factorize_solve_func
    )


def test_small_nv_install_is_idempotent_across_libero_dims_and_coexists_with_blocked():
    """t3 (nv=24) and t8 (nv=22) share a process with t0/t7 (nv=57).

    The small-nv and blocked guards patch different ``solver`` attributes,
    so a process evaluating a mixed task suite must install both without
    either clobbering the other -- and repeated installs across different
    small nv values must stay idempotent, exactly like the blocked path's
    nv=57/nv=39 contract above.
    """
    first = pivot_floor.install_for_model(SimpleNamespace(nv=24))
    second = pivot_floor.install_for_model(SimpleNamespace(nv=22))
    assert first["status"] == second["status"] == "ACTIVE"
    assert second["new_install"] is False
    assert first["nv"] == 24 and first["nv_pad"] == 24 and first["tile_size"] == 24
    assert second["nv"] == 22 and second["nv_pad"] == 22 and second["tile_size"] == 22
    assert first["path"] == second["path"] == "small_nv_unblocked"
    assert (
        solver._update_gradient_cholesky
        is pivot_floor.create_floored_small_nv_cholesky_func
    )

    # Installing a blocked-path model afterwards must not disturb the
    # already-installed small-nv guard, and vice versa (both flags stick).
    blocked = pivot_floor.install_for_model(SimpleNamespace(nv=57))
    assert blocked["path"] == "blocked"
    status = pivot_floor.status()
    assert status["small_nv_installed"] is True
    assert status["blocked_installed"] is True
    assert (
        solver._update_gradient_cholesky
        is pivot_floor.create_floored_small_nv_cholesky_func
    )
    assert (
        _installed_blocked_factory()
        is pivot_floor.create_floored_blocked_factorize_solve_func
    )


def test_real_warp_kernel_preserves_healthy_solution_and_repairs_bad_pivot():
    """The real CUDA kernel must demonstrate both the RED and GREEN legs.

    A healthy SPD system pins the no-op contract: the guarded factorization
    must be bit-identical to the package implementation.  The second world
    contains a negative pivot small enough to reproduce the unguarded
    Cholesky failure; stock must go non-finite and the guard must return a
    finite direction.  This deliberately uses Warp kernels rather than a
    NumPy reimplementation, because Python arithmetic cannot prove what the
    generated CUDA code does at the failing boundary.
    """
    if not wp.is_cuda_available():
        pytest.skip("the NEWTON factorization gate needs a real CUDA device")

    rng = np.random.default_rng(20260828)
    h = np.zeros((2, _MATRIX, _MATRIX), dtype=np.float32)
    b = np.zeros((2, _MATRIX, 1), dtype=np.float32)

    raw = rng.normal(size=(_ACTIVE, _ACTIVE)).astype(np.float32)
    h[0, :_ACTIVE, :_ACTIVE] = (
        raw @ raw.T + _ACTIVE * np.eye(_ACTIVE, dtype=np.float32)
    )
    h[1, :_ACTIVE, :_ACTIVE] = np.eye(_ACTIVE, dtype=np.float32)
    h[1, 10, 10] = -0.25 * pivot_floor.FLOAT32_EPS
    for world in range(2):
        h[world, _ACTIVE:, _ACTIVE:] = np.eye(
            _MATRIX - _ACTIVE, dtype=np.float32
        )
        b[world, :_ACTIVE, 0] = rng.normal(size=_ACTIVE).astype(np.float32)

    h_wp = wp.array(h, dtype=float, device="cuda:0")
    b_wp = wp.array(b, dtype=float, device="cuda:0")

    def launch(kernel):
        u = wp.zeros(h.shape, dtype=float, device="cuda:0")
        x = wp.zeros(b.shape, dtype=float, device="cuda:0")
        wp.launch_tiled(
            kernel,
            dim=2,
            inputs=[h_wp, b_wp],
            outputs=[u, x],
            block_dim=32,
            device="cuda:0",
        )
        wp.synchronize()
        return u.numpy(), x.numpy()

    stock_u, stock_x = launch(_stock_augmented_kernel)
    guard_u, guard_x = launch(_guarded_augmented_kernel)

    np.testing.assert_array_equal(guard_u[0], stock_u[0])
    np.testing.assert_array_equal(guard_x[0], stock_x[0])
    assert not np.isfinite(stock_u[1]).all() or not np.isfinite(stock_x[1]).all()
    assert np.isfinite(guard_u[1]).all()
    assert np.isfinite(guard_x[1]).all()


@pytest.mark.parametrize("nv", _SMALL_NV_DIMS)
def test_real_warp_kernel_small_nv_preserves_healthy_and_repairs_bad_pivot(nv):
    """Same RED/GREEN contract as the blocked gate, for the nv<=32 path.

    This is the kernel-level qualification the HANDOFF asked for before any
    fix code was written: it calls MJWarp's REAL, unmodified
    ``solver._update_gradient_cholesky`` factory (captured at module import
    time, before any test installs a patch) directly at nv=24 and nv=22 --
    the exact dims of the two LIBERO task models
    (``test_predicate_progress_mode_runs_on_t3_and_t8_without_task_id_rules``,
    ``test_episode_cap_below_the_expert_is_refused``,
    ``test_env_flags_a_directional_light_scene``) that the old fail-closed
    check rejected.

    Three worlds per nv, mirroring the nv=57 blocked qualification's
    ``compare_augmented_candidate.py`` methodology:

    * ``healthy_spd`` -- stock and guard must be bit-identical (no-op
      contract on the common case).
    * ``tiny_pivot`` -- a genuinely finite, positive, merely tiny (1e-10)
      diagonal entry. The guard's "never touch a real positive pivot"
      philosophy is pinned here too: stock and guard must still be
      bit-identical, even though the magnitude blows up (this reproduces the
      exact ~2e10 / ~6e9 blow-up recorded in
      ``small_nv_qualification/kernel_probe_negative_pivot.json`` for nv=24
      and nv=22 respectively -- that blow-up is expected float32 behavior on
      a real near-singular SPD system, not something to regularize away).
    * ``negative_pivot`` -- reproduces the exact failure the HANDOFF flagged
      as unverified: stock must go non-finite (confirming the nv<=32 path
      shares the blocked path's defect, real CUDA, no mock), and the guard
      must return a finite direction.
    """
    if not wp.is_cuda_available():
        pytest.skip("the small-nv Newton factorization gate needs a real CUDA device")

    names = ["healthy_spd", "tiny_pivot", "negative_pivot"]
    rng = np.random.default_rng(20260828)
    bad_index = 10

    h = np.zeros((len(names), nv, nv), dtype=np.float32)
    grad = np.zeros((len(names), nv), dtype=np.float32)

    raw = rng.normal(size=(nv, nv)).astype(np.float32)
    h[0] = raw @ raw.T + nv * np.eye(nv, dtype=np.float32)
    h[1] = np.eye(nv, dtype=np.float32)
    h[1, bad_index, bad_index] = 1.0e-10
    h[2] = np.eye(nv, dtype=np.float32)
    h[2, bad_index, bad_index] = -0.25 * pivot_floor.FLOAT32_EPS
    for i in range(len(names)):
        grad[i] = rng.normal(size=nv).astype(np.float32)

    nworld = len(names)
    h_wp = wp.array(h, dtype=float, device="cuda:0")
    grad_wp = wp.array(grad, dtype=float, device="cuda:0")
    state_changed_count = wp.zeros((nworld,), dtype=int, device="cuda:0")
    done = wp.zeros((nworld,), dtype=bool, device="cuda:0")

    def launch(kernel):
        # 3.13 writes three outputs where 3.10.0.2 wrote one: the negated
        # solution (``search``) plus the two scalar reductions.  The RED/GREEN
        # contract below is stated on ``search``; negation is exact in IEEE,
        # so bit-identity and finiteness carry over from ``Mgrad`` unchanged.
        search = wp.zeros((nworld, nv), dtype=float, device="cuda:0")
        search_dot = wp.zeros((nworld,), dtype=float, device="cuda:0")
        decrement = wp.zeros((nworld,), dtype=float, device="cuda:0")
        wp.launch_tiled(
            kernel,
            dim=nworld,
            inputs=[grad_wp, h_wp, state_changed_count, done],
            outputs=[search, search_dot, decrement],
            block_dim=64,
            device="cuda:0",
        )
        wp.synchronize()
        return search.numpy()

    stock_search = launch(stock_small_nv_factory(nv, False))
    guard_search = launch(pivot_floor.create_floored_small_nv_cholesky_func(nv, False))

    # healthy_spd: no-op contract, bit-identical.
    np.testing.assert_array_equal(guard_search[0], stock_search[0])
    assert np.isfinite(stock_search[0]).all()

    # tiny_pivot: finite positive pivot must be preserved exactly, even
    # though float32 makes the solution huge.
    assert np.isfinite(stock_search[1]).all()
    np.testing.assert_array_equal(guard_search[1], stock_search[1])

    # negative_pivot: stock must be the RED leg (non-finite); guard is GREEN.
    assert not np.isfinite(stock_search[2]).all()
    assert np.isfinite(guard_search[2]).all()
