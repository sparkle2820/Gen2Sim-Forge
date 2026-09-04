#!/usr/bin/env python3
"""Fail-closed NEWTON pivot floor for MJWarp 3.10.0.2.

LIBERO's source MJCF uses NEWTON with stiff elliptic contacts.  In float32 the
assembled constraint Hessian can lose positive definiteness even when the
underlying problem is positive definite.  MJWarp 3.10.0.2 dispatches the
Newton-direction Cholesky solve on two different, unguarded code paths keyed
purely by ``nv`` (see ``solver._BLOCK_CHOLESKY_DIM = 32``):

* ``nv > 32`` -- an augmented *blocked* Cholesky factorization
  (``create_blocked_cholesky_augmented_factorize_solve_func``), panelled into
  tiles with an augmented RHS border in the final block.
* ``nv <= 32`` -- a single dense *unblocked* tile factorization
  (``_update_gradient_cholesky``): one ``wp.tile_cholesky_inplace`` call over
  the whole ``nv x nv`` block, fed straight into ``wp.tile_cholesky_solve``.

Neither path checks pivots.  A real CUDA kernel probe against the installed
package (``mujoco_warp._src.solver._update_gradient_cholesky`` called
directly, nv=22 and nv=24 -- the exact dims of LIBERO's t8/t3 models) confirms
the small path shares the defect bit-for-bit: it calls the identical
``wp.tile_cholesky_inplace`` primitive with no diagonal check, so a negative
or non-finite pivot produces a non-finite Mgrad exactly as it does on the
blocked diagonal-block step.  See
``~/Desktop/notes/mjwarp_contact_jitter_20260828/newton_regularization/small_nv_qualification/``
for the falsifiable-hypothesis evidence.  One bad pivot therefore turns the
whole Newton direction non-finite and the next integration step poisons
``qacc/qvel/qpos`` -- on either path.

This module replaces *both* unguarded factories.  It keeps the stock tile
Cholesky fast path on each.  A block/tile is repaired only when the stock
factor has a non-finite or non-positive diagonal; finite positive pivots are
left bit-for-bit unchanged even when the Hessian has a very wide physical
scale.  A bad block/tile is first recomputed with one tile-native
scale-relative diagonal retry; only if that retry is still bad does it enter
the exact scalar per-pivot fallback.  The two repairs use

    max(float32_eps * max(abs(diag(H))), MJ_MINVAL).

The fallback follows the repair proposed in upstream issue #1415 / PR #1488,
adapted first to the augmented blocked factory shipped by 3.10.0.2, and here
to its unblocked small-``nv`` sibling.  The small-``nv`` path has no
panel/Schur-complement structure and no augmented RHS border (the gradient
solve is a separate ``wp.tile_cholesky_solve`` call against the untouched
grad tile, not a merged column), so its guard is simpler: reload the pristine
tile from the untouched ``h_in`` array, retry, and -- if still bad -- run the
same exact scalar pivot-floor fallback used by the blocked guard with
``augmented_border=False``.  Neither repair changes contacts, solver
iterations, geometry, controller gains, rewards or success predicates.  The
installed package is not edited.

Important limits:

* install before the first MJWarp NEWTON kernel is compiled; cached Warp
  kernels cannot be retroactively changed;
* source anchors are checked before replacement on *both* paths.  An upgraded
  MJWarp must be re-qualified instead of accepting a patch that no longer
  reaches its target.
"""
from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any

import warp as wp

from mujoco_warp._src.types import MJ_MINVAL


FLOAT32_EPS = 1.1920929e-07
_ORIGINAL_FACTORY = None
_INSTALLED = False

_EXPECTED_FACTORY_MARKERS = (
    "border_size = block_size - 1",
    "A_kk_tile[border_size, border_size] = 1.0e30",
    'wp.tile_cholesky_inplace(A_kk_tile, fill_mode="upper")',
    "return blocked_cholesky_augmented_factorize_solve_func",
)
_EXPECTED_CALLER_MARKER = (
    "create_blocked_cholesky_augmented_factorize_solve_func(TILE_SIZE, matrix_size)"
)

# --- nv<=32 unblocked single-tile path (solver._update_gradient_cholesky) ---
_SMALL_NV_ORIGINAL_FACTORY = None
_SMALL_NV_INSTALLED = False

_SMALL_NV_EXPECTED_FACTORY_MARKERS = (
    "mat_tile = wp.tile_load(h_in[worldid], shape=(TILE_SIZE, TILE_SIZE))",
    'wp.tile_cholesky_inplace(mat_tile, fill_mode="upper")',
    "input_tile = wp.tile_load(ctx_grad_in[worldid], shape=TILE_SIZE)",
    'output_tile = wp.tile_cholesky_solve(mat_tile, input_tile, fill_mode="upper")',
)
_SMALL_NV_EXPECTED_CALLER_MARKER = "_update_gradient_cholesky(m.nv, skip_noflip)"


@wp.func
def tile_diag_is_usable(t: Any, size: int) -> bool:
    """Accept every finite positive stock pivot; repair only actual failure."""
    usable = bool(True)
    for i in range(size):
        if (not wp.isfinite(t[i, i])) or t[i, i] <= 0.0:
            usable = False
    return usable


@wp.func
def cholesky_mindiag(a: wp.array2d[float], matrix_size: int) -> float:
    max_diag = float(0.0)
    for i in range(matrix_size):
        max_diag = wp.max(max_diag, wp.abs(a[i, i]))
    return wp.max(float(FLOAT32_EPS) * max_diag, float(MJ_MINVAL))


@wp.func
def rebuild_augmented_diagonal_block(
    t: Any,
    a: wp.array2d[float],
    b: wp.array2d[float],
    u: wp.array2d[float],
    k: int,
    block_size: int,
    matrix_size: int,
):
    """Recreate the stock augmented block before applying the pivot floor."""
    border = block_size - 1
    final_block = k + block_size == matrix_size
    for row in range(block_size):
        for col in range(block_size):
            value = a[k + row, k + col]
            if final_block and col == border:
                if row < border:
                    value = b[k + row, 0]
                else:
                    value = 1.0e30
            for previous in range(k):
                value -= u[previous, k + row] * u[previous, k + col]
            t[row, col] = value


@wp.func
def tile_cholesky_floored_inplace(
    t: Any, size: int, mindiag: float, augmented_border: bool
) -> wp.int64:
    """Upper Cholesky with a relative floor; return repaired pivot bits.

    In the final augmented block the last column is the forward-solve RHS, not
    another Hessian column.  A deficient pivot removes its coupling to later
    Hessian columns, but the RHS must still be divided by the floored pivot.
    Zeroing that border made the augmented solve disagree with the already
    qualified standard factorize+solve path and produced a different Newton
    direction exactly when the repair fired.
    """
    deficient = wp.int64(0)
    for col in range(size):
        pivot = t[col, col]
        for previous in range(col):
            pivot -= t[previous, col] * t[previous, col]
        if wp.isfinite(pivot) and pivot >= mindiag:
            root = wp.sqrt(pivot)
            t[col, col] = root
            inverse = 1.0 / root
            for trailing in range(col + 1, size):
                value = t[col, trailing]
                for previous in range(col):
                    value -= t[previous, col] * t[previous, trailing]
                t[col, trailing] = value * inverse
        else:
            deficient |= wp.int64(1) << wp.int64(col)
            root = wp.sqrt(mindiag)
            t[col, col] = root
            for trailing in range(col + 1, size):
                if augmented_border and trailing == size - 1:
                    value = t[col, trailing]
                    for previous in range(col):
                        value -= t[previous, col] * t[previous, trailing]
                    t[col, trailing] = value / root
                else:
                    t[col, trailing] = 0.0
    return deficient


@wp.func
def tile_zero_deficient_rows(
    t: Any,
    deficient: wp.int64,
    size: int,
    preserve_augmented_border: bool,
):
    for row in range(size):
        if ((deficient >> wp.int64(row)) & wp.int64(1)) != wp.int64(0):
            for col in range(size):
                if not (preserve_augmented_border and col == size - 1):
                    t[row, col] = 0.0


@lru_cache(maxsize=None)
def create_floored_blocked_factorize_solve_func(
    block_size: int, matrix_size_static: int
):
    """Stock augmented blocked solve plus a deficient-pivot repair path."""
    border_size = block_size - 1

    @wp.func
    def factorize_solve(
        a: wp.array2d[float],
        b: wp.array2d[float],
        matrix_size: int,
        u: wp.array2d[float],
        x: wp.array2d[float],
    ):
        rhs_tile = wp.tile_zeros(
            shape=(matrix_size_static, 1), dtype=float, storage="shared"
        )
        mindiag = cholesky_mindiag(a, matrix_size)
        retry_diagonal = (
            wp.tile_ones(
                shape=(block_size,), dtype=float, storage="shared"
            )
            * mindiag
        )

        for k in range(0, matrix_size, block_size):
            end = k + block_size
            input_rhs = wp.tile_load(
                b,
                shape=(block_size, 1),
                offset=(k, 0),
                storage="shared",
                bounds_check=False,
            )
            diagonal = wp.tile_load(
                a,
                shape=(block_size, block_size),
                offset=(k, k),
                storage="shared",
                bounds_check=False,
                aligned=True,
            )
            input_diagonal_rhs = wp.tile_view(
                input_rhs, shape=(border_size, 1), offset=(0, 0)
            )
            if end == matrix_size:
                wp.tile_assign(
                    diagonal, input_diagonal_rhs, offset=(0, border_size)
                )
                # Keep the augmented rank-one correction below float32
                # precision, matching MJWarp 3.10.0.2's qualified path.
                diagonal[border_size, border_size] = 1.0e30

            for previous in range(0, k, block_size):
                u_block = wp.tile_load(
                    u,
                    shape=(block_size, block_size),
                    offset=(previous, k),
                    storage="shared",
                    bounds_check=False,
                    aligned=True,
                )
                wp.tile_matmul(
                    wp.tile_transpose(u_block),
                    u_block,
                    diagonal,
                    alpha=-1.0,
                )

            wp.tile_cholesky_inplace(diagonal, fill_mode="upper")
            deficient = wp.int64(0)
            if not tile_diag_is_usable(diagonal, block_size):
                # Recreate the Schur block with tile primitives, then add one
                # scale-relative diagonal unit.  This preserves the stock
                # augmented algorithm and avoids the O(block^3) scalar path
                # on the common roundoff-deficient case.
                diagonal = wp.tile_load(
                    a,
                    shape=(block_size, block_size),
                    offset=(k, k),
                    storage="shared",
                    bounds_check=False,
                    aligned=True,
                )
                if end == matrix_size:
                    wp.tile_assign(
                        diagonal,
                        input_diagonal_rhs,
                        offset=(0, border_size),
                    )
                    diagonal[border_size, border_size] = 1.0e30
                for previous in range(0, k, block_size):
                    u_block = wp.tile_load(
                        u,
                        shape=(block_size, block_size),
                        offset=(previous, k),
                        storage="shared",
                        bounds_check=False,
                        aligned=True,
                    )
                    wp.tile_matmul(
                        wp.tile_transpose(u_block),
                        u_block,
                        diagonal,
                        alpha=-1.0,
                    )
                diagonal = wp.tile_diag_add(diagonal, retry_diagonal)
                wp.tile_cholesky_inplace(diagonal, fill_mode="upper")

                if not tile_diag_is_usable(diagonal, block_size):
                    rebuild_augmented_diagonal_block(
                        diagonal, a, b, u, k, block_size, matrix_size
                    )
                    deficient = tile_cholesky_floored_inplace(
                        diagonal,
                        block_size,
                        mindiag,
                        end == matrix_size,
                    )
            diagonal_border = wp.tile_view(
                diagonal, shape=(border_size, 1), offset=(0, border_size)
            )
            if end == matrix_size:
                wp.tile_assign(rhs_tile, diagonal_border, offset=(k, 0))
            wp.tile_store(
                u, diagonal, offset=(k, k), bounds_check=False, aligned=True
            )

            for trailing in range(end, matrix_size, block_size):
                panel = wp.tile_load(
                    a,
                    shape=(block_size, block_size),
                    offset=(k, trailing),
                    storage="shared",
                    bounds_check=False,
                    aligned=True,
                )
                if trailing + block_size == matrix_size:
                    wp.tile_assign(
                        panel, input_rhs, offset=(0, border_size)
                    )
                for previous in range(0, k, block_size):
                    u_previous_diagonal = wp.tile_load(
                        u,
                        shape=(block_size, block_size),
                        offset=(previous, k),
                        storage="shared",
                        bounds_check=False,
                        aligned=True,
                    )
                    u_previous_trailing = wp.tile_load(
                        u,
                        shape=(block_size, block_size),
                        offset=(previous, trailing),
                        storage="shared",
                        bounds_check=False,
                        aligned=True,
                    )
                    wp.tile_matmul(
                        wp.tile_transpose(u_previous_diagonal),
                        u_previous_trailing,
                        panel,
                        alpha=-1.0,
                    )
                wp.tile_lower_solve_inplace(
                    wp.tile_transpose(diagonal), panel
                )
                if deficient != wp.int64(0):
                    tile_zero_deficient_rows(
                        panel,
                        deficient,
                        block_size,
                        trailing + block_size == matrix_size,
                    )
                panel_border = wp.tile_view(
                    panel, shape=(block_size, 1), offset=(0, border_size)
                )
                if trailing + block_size == matrix_size:
                    wp.tile_assign(rhs_tile, panel_border, offset=(k, 0))
                wp.tile_store(
                    u,
                    panel,
                    offset=(k, trailing),
                    bounds_check=False,
                    aligned=True,
                )

        for row in range(matrix_size - block_size, -1, -block_size):
            end = row + block_size
            value = wp.tile_view(
                rhs_tile, shape=(block_size, 1), offset=(row, 0)
            )
            for trailing in range(end, matrix_size, block_size):
                u_block = wp.tile_load(
                    u,
                    shape=(block_size, block_size),
                    offset=(row, trailing),
                    storage="shared",
                    bounds_check=False,
                    aligned=True,
                )
                x_block = wp.tile_view(
                    rhs_tile,
                    shape=(block_size, 1),
                    offset=(trailing, 0),
                )
                wp.tile_matmul(u_block, x_block, value, alpha=-1.0)
            u_block = wp.tile_load(
                u,
                shape=(block_size, block_size),
                offset=(row, row),
                storage="shared",
                bounds_check=False,
                aligned=True,
            )
            wp.tile_upper_solve_inplace(u_block, value)

        wp.tile_store(x, rhs_tile, offset=(0, 0), bounds_check=False)

    return factorize_solve


@lru_cache(maxsize=None)
def create_floored_small_nv_cholesky_func(tile_size: int, skip_noflip: bool = False):
    """Drop-in replacement for MJWarp's unguarded ``nv<=32`` single-tile Cholesky.

    Stock loads the whole ``nv x nv`` block once, calls
    ``wp.tile_cholesky_inplace`` with no pivot check, and feeds the (possibly
    non-finite) factor straight into ``wp.tile_cholesky_solve``.  This is the
    exact same primitive as the blocked path's diagonal-block step, so it
    carries the identical non-finite-pivot defect -- confirmed with the real
    CUDA kernel at nv=22/24 (LIBERO t8/t3 dims); see
    ``kernel_probe_negative_pivot.json`` in this module's qualification notes.

    Unlike the blocked ``nv>32`` path, there is no panel/Schur-complement
    structure and no augmented RHS border: the gradient solve is a separate
    ``wp.tile_cholesky_solve`` call against the untouched grad tile, not a
    merged matrix column.  So the repair is a direct diagonal retry followed
    by the same exact scalar pivot-floor fallback used by the blocked guard
    (``augmented_border=False`` -- there is no border to preserve).  A block
    is repaired only when the stock factor has a non-finite or non-positive
    diagonal; any finite positive pivot is left bit-for-bit unchanged.

    ``h_in[worldid]`` in global memory is never mutated by
    ``wp.tile_cholesky_inplace`` (it only mutates the loaded shared-memory
    tile), so every retry reloads a pristine copy exactly as the blocked
    guard's diagonal-block retry does.
    """
    SKIP_NOFLIP = skip_noflip

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(
        # In:
        ctx_grad_in: wp.array2d[float],
        h_in: wp.array3d[float],
        state_changed_count_in: wp.array[int],
        ctx_done_in: wp.array[bool],
        # Out:
        ctx_Mgrad_out: wp.array2d[float],
    ):
        worldid = wp.tid()
        TILE_SIZE = wp.static(tile_size)

        if ctx_done_in[worldid]:
            return

        # Fast path: skip the solve (see the blocked skip_unchanged variant).
        if wp.static(SKIP_NOFLIP):
            if state_changed_count_in[worldid] == 0:
                return

        mat_tile = wp.tile_load(h_in[worldid], shape=(TILE_SIZE, TILE_SIZE))
        wp.tile_cholesky_inplace(mat_tile, fill_mode="upper")

        if not tile_diag_is_usable(mat_tile, TILE_SIZE):
            mindiag = cholesky_mindiag(h_in[worldid], TILE_SIZE)
            retry_diagonal = (
                wp.tile_ones(shape=(TILE_SIZE,), dtype=float, storage="shared")
                * mindiag
            )
            mat_tile = wp.tile_load(h_in[worldid], shape=(TILE_SIZE, TILE_SIZE))
            mat_tile = wp.tile_diag_add(mat_tile, retry_diagonal)
            wp.tile_cholesky_inplace(mat_tile, fill_mode="upper")

            if not tile_diag_is_usable(mat_tile, TILE_SIZE):
                mat_tile = wp.tile_load(h_in[worldid], shape=(TILE_SIZE, TILE_SIZE))
                tile_cholesky_floored_inplace(mat_tile, TILE_SIZE, mindiag, False)

        input_tile = wp.tile_load(ctx_grad_in[worldid], shape=TILE_SIZE)
        output_tile = wp.tile_cholesky_solve(mat_tile, input_tile, fill_mode="upper")
        wp.tile_store(ctx_Mgrad_out[worldid], output_tile)

    return kernel


def _assert_supported_source(solver) -> None:
    try:
        factory_source = inspect.getsource(
            solver.create_blocked_cholesky_augmented_factorize_solve_func
        )
        caller_source = inspect.getsource(
            solver._update_gradient_cholesky_blocked
        )
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            "E_NEWTON_PIVOT_FLOOR_SOURCE_UNREADABLE: cannot verify MJWarp "
            "blocked Cholesky before patching"
        ) from exc
    missing = [
        marker for marker in _EXPECTED_FACTORY_MARKERS
        if marker not in factory_source
    ]
    if missing or _EXPECTED_CALLER_MARKER not in caller_source:
        raise RuntimeError(
            "E_NEWTON_PIVOT_FLOOR_UPSTREAM_DRIFT: MJWarp's blocked Cholesky "
            f"no longer matches the qualified 3.10.0.2 source; missing={missing}, "
            f"caller_match={_EXPECTED_CALLER_MARKER in caller_source}. "
            "Re-derive and re-run the RED/locality/closed-loop gates."
        )


def _assert_supported_small_nv_source(solver) -> None:
    try:
        factory_source = inspect.getsource(solver._update_gradient_cholesky)
        caller_source = inspect.getsource(solver._cholesky_factorize_solve)
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            "E_NEWTON_PIVOT_FLOOR_SMALL_NV_SOURCE_UNREADABLE: cannot verify "
            "MJWarp's nv<=32 single-tile Cholesky before patching"
        ) from exc
    missing = [
        marker for marker in _SMALL_NV_EXPECTED_FACTORY_MARKERS
        if marker not in factory_source
    ]
    if missing or _SMALL_NV_EXPECTED_CALLER_MARKER not in caller_source:
        raise RuntimeError(
            "E_NEWTON_PIVOT_FLOOR_SMALL_NV_UPSTREAM_DRIFT: MJWarp's nv<=32 "
            f"single-tile Cholesky no longer matches the qualified 3.10.0.2 "
            f"source; missing={missing}, caller_match="
            f"{_SMALL_NV_EXPECTED_CALLER_MARKER in caller_source}. Re-derive "
            "and re-run the small-nv RED/GREEN gate before admitting this "
            "model."
        )


def _validate_model(solver, mjm) -> dict:
    nv = int(mjm.nv)
    block_limit = int(solver._BLOCK_CHOLESKY_DIM)
    if nv <= 0:
        raise RuntimeError(
            f"E_NEWTON_PIVOT_FLOOR_INVALID_NV: model nv={nv} has no degrees "
            "of freedom for a Newton solve."
        )
    if nv <= block_limit:
        return {
            "nv": nv,
            "nv_pad": nv,
            "tile_size": nv,
            "blocked_threshold": block_limit,
            "path": "small_nv_unblocked",
        }
    tile_size = int(solver.types.TILE_SIZE_JTDAJ_DENSE)
    nv_pad = ((nv + tile_size - 1) // tile_size) * tile_size
    return {
        "nv": nv,
        "nv_pad": nv_pad,
        "tile_size": tile_size,
        "blocked_threshold": block_limit,
        "path": "blocked",
    }


def install_for_model(mjm) -> dict:
    """Install once per path and validate that this model uses a guarded path.

    Both the ``nv>32`` blocked path and the ``nv<=32`` single-tile path are
    unguarded in stock MJWarp 3.10.0.2 (see module docstring for the real
    CUDA kernel evidence).  A process that evaluates a mix of task models
    (LIBERO nv ranges roughly 22-57) installs whichever guard(s) its models
    actually dispatch to; the two patches touch different ``solver``
    attributes and coexist without conflict.
    """
    global _ORIGINAL_FACTORY, _INSTALLED, _SMALL_NV_ORIGINAL_FACTORY, _SMALL_NV_INSTALLED
    from mujoco_warp._src import solver

    model = _validate_model(solver, mjm)

    if model["path"] == "small_nv_unblocked":
        if _SMALL_NV_INSTALLED:
            return {
                "status": "ACTIVE",
                "new_install": False,
                "implementation": "small_nv_unblocked_failure_guard_then_pivot_floor",
                "float32_eps": FLOAT32_EPS,
                **model,
            }
        _assert_supported_small_nv_source(solver)
        _SMALL_NV_ORIGINAL_FACTORY = solver._update_gradient_cholesky
        solver._update_gradient_cholesky = create_floored_small_nv_cholesky_func
        _SMALL_NV_INSTALLED = True
        return {
            "status": "ACTIVE",
            "new_install": True,
            "implementation": "small_nv_unblocked_failure_guard_then_pivot_floor",
            "float32_eps": FLOAT32_EPS,
            **model,
        }

    if _INSTALLED:
        return {
            "status": "ACTIVE",
            "new_install": False,
            "implementation": "augmented_blocked_failure_guard_then_pivot_floor",
            "float32_eps": FLOAT32_EPS,
            **model,
        }

    _assert_supported_source(solver)
    _ORIGINAL_FACTORY = (
        solver.create_blocked_cholesky_augmented_factorize_solve_func
    )
    solver.create_blocked_cholesky_augmented_factorize_solve_func = (
        create_floored_blocked_factorize_solve_func
    )
    _INSTALLED = True
    return {
        "status": "ACTIVE",
        "new_install": True,
        "implementation": "augmented_blocked_failure_guard_then_pivot_floor",
        "float32_eps": FLOAT32_EPS,
        **model,
    }


def status() -> dict:
    return {
        "installed": bool(_INSTALLED) or bool(_SMALL_NV_INSTALLED),
        "blocked_installed": bool(_INSTALLED),
        "small_nv_installed": bool(_SMALL_NV_INSTALLED),
        "implementation": "augmented_blocked_failure_guard_then_pivot_floor",
        "small_nv_implementation": "small_nv_unblocked_failure_guard_then_pivot_floor",
        "float32_eps": FLOAT32_EPS,
    }
