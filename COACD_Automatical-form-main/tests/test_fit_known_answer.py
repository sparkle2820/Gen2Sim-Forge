#!/usr/bin/env python3
"""Known-answer checks for coacd_autofit.fit.

Why this file exists
--------------------
`coacd_autofit` shipped without tests, and the upstream test it leans on
(`pipeline/assets/test_coacd_surface_metrics.py`) originally asserted only that
distances come out *zero*: the candidate there exactly tiles the source. A
uniform scale error, a metre/millimetre mixup, or a function that always returns
0 all pass a zero-check.

`fit.fit_error_mm` is precisely where a unit bug would live -- it multiplies the
metre-valued distances by 1000. So pin a magnitude that can be computed by hand.

Geometry (all analytic):
    source    : cube, half-extent 1.0 m
    collision : concentric cube, half-extent 0.8 m
    gap   (source -> collision) worst at a source corner (1,1,1) -> (0.8,0.8,0.8)
          = sqrt(3) * 0.2 m = 346.41 mm
    bulge (collision -> source) is a flat 0.2 m = 200.00 mm
    hausdorff = max(gap, bulge) = 346.41 mm

Run:
    python3 COACD_Automatical-form-main/tests/test_fit_known_answer.py
(must run inside the embodied-sim-pipeline checkout -- fit.py imports the
validated geometry helpers from ../pipeline/assets at runtime, located via ../pipeline/_modpath.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coacd_autofit import fit  # noqa: E402


def _cube_parts(half_extent: float):
    """A single-hull 'collision set' in the (vertices, faces) form CoACD returns."""
    box = trimesh.creation.box(extents=(half_extent * 2,) * 3)
    return [(np.asarray(box.vertices), np.asarray(box.faces))]


def test_known_answer_mm() -> None:
    source = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    m = fit.fit_error_mm(_cube_parts(0.8), source, n_samples=20000, seed=0)

    exp_gap = float(np.sqrt(3.0) * 0.2 * 1000)   # 346.41 mm
    exp_bulge = 200.0                            # mm
    for name, got, want in (("gap_max_mm", m["gap_max_mm"], exp_gap),
                            ("bulge_max_mm", m["bulge_max_mm"], exp_bulge),
                            ("hausdorff_mm", m["hausdorff_mm"], exp_gap)):
        assert abs(got - want) < 0.02 * want, (
            f"{name}: expected ~{want:.2f} mm, got {got:.2f} mm. "
            f"A value near 0 means distances are not computed at all; a value off "
            f"by ~1000x means the metre->millimetre conversion is wrong; a value "
            f"off by sqrt(3) means only face-centre distances are being sampled.")
    assert m["n_parts"] == 1
    print(f"PASS test_known_answer_mm (gap {m['gap_max_mm']:.2f} / "
          f"bulge {m['bulge_max_mm']:.2f} / hausdorff {m['hausdorff_mm']:.2f} mm)")


def test_identical_meshes_are_zero() -> None:
    """The complement of the check above: a perfect fit must read ~0.

    Kept because the two together bracket the metric -- one proves it is not
    stuck at zero, the other proves it is not adding a constant offset.
    """
    source = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    m = fit.fit_error_mm(_cube_parts(1.0), source, n_samples=20000, seed=0)
    assert m["hausdorff_mm"] < 1e-6, (
        f"identical geometry must give ~0 mm, got {m['hausdorff_mm']:.6g}")
    print(f"PASS test_identical_meshes_are_zero ({m['hausdorff_mm']:.3g} mm)")


def test_determinism() -> None:
    """The README promises same mesh + threshold + seed reproduces exactly.

    `deterministic_points` is the reason coacd_autofit does not call
    `trimesh.sample.sample_surface` directly; if that ever regresses, the tool's
    central reproducibility claim silently breaks.
    """
    source = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    parts = _cube_parts(0.8)
    a = fit.fit_error_mm(parts, source, n_samples=5000, seed=0)
    b = fit.fit_error_mm(parts, source, n_samples=5000, seed=0)
    assert a["hausdorff_mm"] == b["hausdorff_mm"], (
        f"same seed must reproduce bitwise: {a['hausdorff_mm']} vs {b['hausdorff_mm']}")

    # Check that the seed reaches the sampler using a statistic that actually
    # depends on the sample. `hausdorff_mm` does NOT: on a box the extremum sits
    # at a corner, and corners are always included via vertex_samples, so the max
    # is seed-independent by construction. Asserting on it was my error -- it
    # failed against correct code. The mean over sampled surface points is the
    # right probe.
    c = fit.fit_error_mm(parts, source, n_samples=5000, seed=1)
    assert a["hausdorff_mm"] == c["hausdorff_mm"], (
        "on a box the max is attained at always-sampled corners, so it should be "
        f"seed-independent: {a['hausdorff_mm']} vs {c['hausdorff_mm']}")
    assert a["gap_mean_mm"] != c["gap_mean_mm"], (
        f"a different seed gave an identical sample mean ({a['gap_mean_mm']}) -- "
        f"the seed is not reaching deterministic_points")
    print(f"PASS test_determinism (same seed bitwise equal; max seed-independent "
          f"{a['hausdorff_mm']:.3f}; mean moves {a['gap_mean_mm']:.4f} -> {c['gap_mean_mm']:.4f})")


def main() -> int:
    test_known_answer_mm()
    test_identical_meshes_are_zero()
    test_determinism()
    print("all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
