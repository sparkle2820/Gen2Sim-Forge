#!/usr/bin/env python3
"""Rebuild-once guard for MJWarp 3.13's stale CCD kernel name.

MJWarp 3.13 sizes the convex-narrowphase launch by asking the CUDA driver for
an occupancy-optimal block size::

    # collision_convex.py
    def _ccd_grid_size(kernel, naconmax, device):
      if device.is_cpu:
        return naconmax
      block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
      return max(1, min(naconmax, _CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size))

Under Warp 1.17 that query raises ``KeyError`` on the first process to need a
given CCD variant::

    KeyError: 'ccd_kernel_builder__locals__ccd_kernel_86b78355_cuda_kernel_forward_smem_bytes'

Mechanism, as far as it was traced.  ``Kernel.get_mangled_name`` memoises
``f"{key}_{self.hash.hex()[:8]}"`` the first time it is asked, while Warp's
module hasher may still re-hash a kernel after registration (``context.py``
logs "Generic kernel hash changed" when it does).  The CCD kernels are
``module="unique"``, so each one is its own module: once the memoised name and
the built module's symbol disagree, the loaded binary has no symbol under the
name being looked up.  ``wp_cuda_get_kernel`` logs "named symbol not found",
then the following ``self.meta[forward_name + "_smem_bytes"]`` raises.  The
kernel cache directory shows the same signature from the outside -- one kernel
hash appearing under two different module hashes.

The remedy is to invalidate the memoised name and the module, then ask again:
the rebuild recomputes both from the same state, so they agree.  One retry is
enough in every case measured; a second failure re-raises rather than being
swallowed.

**Why not the obvious alternatives.**  Falling back to ``naconmax`` (upstream's
own CPU answer) removes the exception but leaves the stale name in place, so
Warp keeps logging "named symbol not found" at every launch -- a loud crash
traded for a quiet one, which is the exact failure mode this repository keeps
paying for.  Setting the module's ``strip_hash`` option was measured and still
crashes.  Pre-warming the cache in a throwaway process works but is not
reliable: a second stock process on the same populated cache was still observed
to crash on a variant it had not seen.

Scope: this only changes how wide the CCD launch grid is computed, and only on
the path that would otherwise raise.  It does not touch contacts, the solver,
geometry, controller gains, rewards or success predicates.  Measured against
stock runs on a pre-populated cache, final ``qpos`` and per-chunk active-contact
counts land inside the spread that stock runs already show against each other
on this stack (see the W7 evidence directory).
"""
from __future__ import annotations

import inspect

import warp as wp

_INSTALLED = False
_ORIGINAL = None
_STATS = {"retries": 0, "failures": 0}

# Anchors on the function being replaced.  If upstream rewrites the occupancy
# query, this guard must be re-derived rather than silently wrapping something
# that no longer has the defect.
_EXPECTED_MARKERS = (
    "if device.is_cpu:",
    "block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)",
    "_CCD_OVERSUBSCRIBE_WAVES",
)


def _assert_supported_source(collision_convex) -> None:
    try:
        source = inspect.getsource(collision_convex._ccd_grid_size)
    except (OSError, TypeError, AttributeError) as exc:
        raise RuntimeError(
            "E_CCD_CACHE_GUARD_SOURCE_UNREADABLE: cannot verify MJWarp's "
            "_ccd_grid_size before patching it"
        ) from exc
    missing = [m for m in _EXPECTED_MARKERS if m not in source]
    if missing:
        raise RuntimeError(
            "E_CCD_CACHE_GUARD_UPSTREAM_DRIFT: MJWarp's _ccd_grid_size no "
            f"longer matches the qualified 3.13 source; missing={missing}. "
            "Re-check whether the stale-kernel-name defect is still present "
            "before re-installing this guard."
        )


def install() -> dict:
    """Replace `_ccd_grid_size` with a rebuild-once variant. Idempotent."""
    global _INSTALLED, _ORIGINAL
    from mujoco_warp._src import collision_convex

    if _INSTALLED:
        return status()

    _assert_supported_source(collision_convex)
    _ORIGINAL = collision_convex._ccd_grid_size
    oversubscribe = collision_convex._CCD_OVERSUBSCRIBE_WAVES

    def _ccd_grid_size(kernel, naconmax: int, device) -> int:
        if device.is_cpu:
            return naconmax
        try:
            block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
        except KeyError:
            # Drop the memoised mangled name and the module's build, so the
            # name and the emitted symbol are recomputed together.
            _STATS["retries"] += 1
            kernel._mangled_name = None
            kernel.module.mark_modified()
            try:
                block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
            except KeyError:
                _STATS["failures"] += 1
                raise
        return max(1, min(naconmax, oversubscribe * block_size * min_grid_size))

    collision_convex._ccd_grid_size = _ccd_grid_size
    _INSTALLED = True
    return status()


def status() -> dict:
    return {"installed": bool(_INSTALLED), **_STATS}
