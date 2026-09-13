#!/usr/bin/env python3
"""Regression tests for the audit's F02: the NPZ colour-semantics conflict.

`gsplat_npz_v1` stores an array named `sh_coefficients` and nothing saying what
its numbers mean.  Two producers in this repo filled it differently -- S0 with
real SH DC coefficients, Stage1 with the literal linear RGB it trained -- and
both files carry the same schema name.  A unified consumer would silently render
one producer's asset through the other's decoding, which is a large error that
looks entirely plausible.

These tests pin the property that matters: the same loader, given either
producer's file, must hand the renderer the right thing, and must refuse to
guess when the file predates the contract.
"""
import os
import sys

import numpy as np
import pytest

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline":
    _parent = os.path.dirname(_p)
    if _parent == _p:
        raise RuntimeError("could not locate the pipeline/ root from %s" % __file__)
    _p = _parent
sys.path.insert(0, _p)
sys.path.insert(0, os.path.join(_p, "appearance"))

from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB,
    COLOR_SH_DC,
    GSPLAT_NPZ_V2,
    colors_for_rasterization,
    file_sha256,
    load_gsplat_npz,
    load_gsplat_npz_v1,
    write_gsplat_npz_v1,
    write_gsplat_npz_v2,
)


def arrays(count=5, degree=0, fill=0.7):
    q = np.zeros((count, 4), np.float32)
    q[:, 0] = 1.0
    return {
        "means_splat_m": np.zeros((count, 3), np.float32),
        "quats_wxyz": q,
        "scales_m": np.full((count, 3), 0.01, np.float32),
        "opacities": np.full((count,), 0.5, np.float32),
        "sh_coefficients": np.full((count, (degree + 1) ** 2, 3), fill, np.float32),
    }


def test_a_v2_file_states_its_encoding_and_is_read_back_by_it(tmp_path):
    for encoding in (COLOR_DIRECT_RGB, COLOR_SH_DC):
        p = tmp_path / ("a_%s.npz" % encoding)
        sha = write_gsplat_npz_v2(p, color_encoding=encoding, **arrays())
        art = load_gsplat_npz(p, expected_sha256=sha)
        assert art.color_encoding == encoding
        assert art.color_encoding_declared is True
        assert art.schema == GSPLAT_NPZ_V2


def test_a_v1_file_refuses_to_load_without_an_explicit_assumption(tmp_path):
    """The whole point: v1 carries no answer, so the caller must state one."""
    p = tmp_path / "legacy.npz"
    sha = write_gsplat_npz_v1(p, **arrays())
    with pytest.raises(ValueError, match="assume_color_encoding"):
        load_gsplat_npz(p, expected_sha256=sha)
    art = load_gsplat_npz(p, expected_sha256=sha,
                          assume_color_encoding=COLOR_DIRECT_RGB)
    assert art.color_encoding == COLOR_DIRECT_RGB
    assert art.color_encoding_declared is False, \
        "an assumed encoding must not be reported as declared"


def test_the_two_encodings_really_do_decode_differently(tmp_path):
    """If they agreed, none of this would matter -- show that they do not.

    Note the fill value.  `0.5 + C0*x = x` has a fixed point at
    x = 0.5/(1 - 0.28209) = 0.6964, so the two readings very nearly coincide
    near 0.7 -- an earlier draft of this test picked 0.7 and measured a
    difference of 0.0025.  That near-agreement at one particular brightness is
    part of why the conflation could hide; the test uses a dark value instead.
    """
    p = tmp_path / "a.npz"
    sha = write_gsplat_npz_v2(p, color_encoding=COLOR_DIRECT_RGB, **arrays(fill=0.05))
    art = load_gsplat_npz(p, expected_sha256=sha)
    colors, degree = colors_for_rasterization(art)
    assert degree is None and colors.shape == (5, 3)
    as_rgb = float(colors[0, 0])

    q = tmp_path / "b.npz"
    sha2 = write_gsplat_npz_v2(q, color_encoding=COLOR_SH_DC, **arrays(fill=0.05))
    art2 = load_gsplat_npz(q, expected_sha256=sha2)
    coeffs, degree2 = colors_for_rasterization(art2)
    assert degree2 == 0 and coeffs.ndim == 3
    # what a viewer would show for the SH reading of the same stored numbers
    as_sh = 0.5 + 0.28209479177387814 * float(coeffs[0, 0, 0])
    assert abs(as_rgb - as_sh) > 0.1, (
        "the two readings of identical bytes differ by %.4f; that difference is "
        "the silent error v1 allowed" % abs(as_rgb - as_sh))


def test_an_unknown_encoding_is_rejected_at_write(tmp_path):
    with pytest.raises(ValueError, match="color_encoding"):
        write_gsplat_npz_v2(tmp_path / "a.npz", color_encoding="srgb", **arrays())


def test_color_encoding_is_required_not_defaulted(tmp_path):
    with pytest.raises(TypeError):
        write_gsplat_npz_v2(tmp_path / "a.npz", **arrays())


def test_the_strict_v1_loader_rejects_a_v2_file_loudly(tmp_path):
    """Old readers must error, not misread the extra field."""
    p = tmp_path / "a.npz"
    sha = write_gsplat_npz_v2(p, color_encoding=COLOR_SH_DC, **arrays())
    with pytest.raises(ValueError, match="field mismatch"):
        load_gsplat_npz_v1(p, expected_sha256=sha)


def test_an_artifact_without_an_encoding_cannot_be_handed_to_a_renderer(tmp_path):
    p = tmp_path / "a.npz"
    sha = write_gsplat_npz_v1(p, **arrays())
    art = load_gsplat_npz_v1(p, expected_sha256=sha)
    with pytest.raises(ValueError, match="no color_encoding"):
        colors_for_rasterization(art)


def test_higher_degree_sh_is_passed_whole_with_its_degree(tmp_path):
    p = tmp_path / "a.npz"
    sha = write_gsplat_npz_v2(p, color_encoding=COLOR_SH_DC, **arrays(degree=2))
    art = load_gsplat_npz(p, expected_sha256=sha)
    coeffs, degree = colors_for_rasterization(art)
    assert degree == 2
    assert coeffs.shape == (5, 9, 3)


def test_sha256_still_guards_the_bytes(tmp_path):
    p = tmp_path / "a.npz"
    write_gsplat_npz_v2(p, color_encoding=COLOR_SH_DC, **arrays())
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_gsplat_npz(p, expected_sha256="0" * 64)
    assert file_sha256(p)


def test_the_two_encodings_coincide_at_one_brightness():
    """Documented because it is why a wrong reading can look right.

    Any check of the colour contract that happens to sample near this value
    will see almost no difference and conclude, wrongly, that the encoding does
    not matter.
    """
    c0 = 0.28209479177387814
    fixed = 0.5 / (1.0 - c0)
    assert abs((0.5 + c0 * fixed) - fixed) < 1e-12
    assert 0.69 < fixed < 0.70
