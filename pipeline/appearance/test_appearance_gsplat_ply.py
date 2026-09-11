#!/usr/bin/env python3
"""Pin the PLY interchange conventions.

Every test here exists because getting the corresponding convention wrong
produces a file that loads without complaint and renders subtly -- or wildly --
wrong, which is the failure mode a round-trip assert alone does NOT catch: a
self-consistent writer/reader pair agrees with itself no matter which
convention it invented.  So the byte-layout tests below check the file against
the INRIA spec directly, not against our own reader.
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

from appearance_gsplat_ply import (  # noqa: E402
    COLOR_DIRECT_RGB,
    COLOR_SH_DC,
    OPACITY_EPS,
    PLY_SH_C0,
    read_splat_ply,
    write_splat_ply,
)


def make_arrays(count=7, degree=0, seed=0):
    rng = np.random.default_rng(seed)
    quats = rng.normal(size=(count, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    return {
        "means_splat_m": rng.normal(scale=0.3, size=(count, 3)).astype(np.float32),
        "quats_wxyz": quats.astype(np.float32),
        "scales_m": rng.uniform(1e-3, 5e-2, size=(count, 3)).astype(np.float32),
        "opacities": rng.uniform(0.05, 0.95, size=count).astype(np.float32),
        "sh_coefficients": rng.uniform(0.0, 1.0, size=(count, (degree + 1) ** 2, 3)).astype(np.float32),
    }


def test_round_trip_direct_rgb_recovers_every_array(tmp_path):
    arrays = make_arrays()
    report = write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_DIRECT_RGB, **arrays)
    assert report["point_count"] == 7
    assert report["sh_degree"] == 0
    assert report["opacities_clamped"] == 0
    back = read_splat_ply(tmp_path / "a.ply")
    assert back["color_convention"] == COLOR_DIRECT_RGB
    assert back["color_convention_declared"] is True
    np.testing.assert_array_equal(back["means_splat_m"], arrays["means_splat_m"])
    np.testing.assert_array_equal(back["quats_wxyz"], arrays["quats_wxyz"])
    # scales and opacities pass through log/exp and logit/sigmoid in float32
    np.testing.assert_allclose(back["scales_m"], arrays["scales_m"], rtol=1e-6)
    np.testing.assert_allclose(back["opacities"], arrays["opacities"], atol=1e-6)
    np.testing.assert_allclose(back["sh_coefficients"], arrays["sh_coefficients"], atol=1e-6)


def test_f_dc_column_holds_the_inria_transform_not_the_raw_rgb(tmp_path):
    """The whole point of the module: RGB must be re-encoded, not copied.

    A writer that dumped our direct-RGB values straight into f_dc would pass any
    round-trip test written against its own reader, and would render washed out
    in every third-party viewer.  Check the bytes against the INRIA formula.
    """
    arrays = make_arrays(count=4)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_DIRECT_RGB, **arrays)
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(4, -1)
    f_dc = table[:, 6:9]
    rgb = arrays["sh_coefficients"][:, 0, :]
    np.testing.assert_allclose(f_dc, (rgb - 0.5) / PLY_SH_C0, rtol=1e-5)
    assert not np.allclose(f_dc, rgb), "f_dc was written as raw RGB"
    # and the documented viewer formula recovers the original colour
    np.testing.assert_allclose(0.5 + PLY_SH_C0 * f_dc, rgb, atol=1e-5)


def test_sh_dc_convention_passes_band0_through_untouched(tmp_path):
    arrays = make_arrays(count=4)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_SH_DC, **arrays)
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(4, -1)
    np.testing.assert_array_equal(table[:, 6:9], arrays["sh_coefficients"][:, 0, :])


def test_scale_and_opacity_columns_are_unactivated(tmp_path):
    arrays = make_arrays(count=5)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_DIRECT_RGB, **arrays)
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(5, -1)
    opacity, scales = table[:, 9], table[:, 10:13]
    np.testing.assert_allclose(scales, np.log(arrays["scales_m"]), rtol=1e-6)
    p = arrays["opacities"].astype(np.float64)
    np.testing.assert_allclose(opacity, np.log(p / (1.0 - p)), rtol=1e-5)
    assert np.all(scales < 0.0), "log of sub-metre scales must be negative"


def test_rot_columns_are_w_first(tmp_path):
    arrays = make_arrays(count=3)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_DIRECT_RGB, **arrays)
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(3, -1)
    np.testing.assert_array_equal(table[:, 13:17], arrays["quats_wxyz"])


def test_saturated_opacity_is_clamped_and_reported_not_written_as_inf(tmp_path):
    """A long fit really does push sigmoid to exactly 1.0 in float32."""
    arrays = make_arrays(count=4)
    arrays["opacities"] = np.array([0.0, 1.0, 0.5, 1.0], dtype=np.float32)
    report = write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_DIRECT_RGB, **arrays)
    assert report["opacities_clamped"] == 3
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(4, -1)
    assert np.all(np.isfinite(table)), "non-finite value reached the PLY"
    back = read_splat_ply(tmp_path / "a.ply")
    assert back["opacities"][0] == pytest.approx(OPACITY_EPS, abs=1e-7)
    assert back["opacities"][1] == pytest.approx(1.0 - OPACITY_EPS, abs=1e-7)
    assert back["opacities"][2] == pytest.approx(0.5, abs=1e-6)


def test_higher_degree_sh_uses_channel_major_f_rest(tmp_path):
    """INRIA stores every coefficient of R, then G, then B -- not interleaved."""
    arrays = make_arrays(count=2, degree=1)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_SH_DC, **arrays)
    header = (tmp_path / "a.ply").read_bytes().split(b"end_header")[0].decode()
    assert header.count("property float f_rest_") == 9  # 3 * ((1+1)^2 - 1)
    raw = (tmp_path / "a.ply").read_bytes()
    body = raw[raw.find(b"end_header\n") + len(b"end_header\n"):]
    table = np.frombuffer(body, dtype="<f4").reshape(2, -1)
    rest = table[:, 9:18]
    expected = arrays["sh_coefficients"][:, 1:, :].transpose(0, 2, 1).reshape(2, 9)
    np.testing.assert_array_equal(rest, expected)
    back = read_splat_ply(tmp_path / "a.ply")
    assert back["sh_degree"] == 1
    np.testing.assert_allclose(back["sh_coefficients"], arrays["sh_coefficients"], atol=1e-6)


def test_undeclared_file_is_read_as_sh_dc_and_says_so(tmp_path):
    """Third-party files carry no comment; assuming sh_dc must be visible."""
    arrays = make_arrays(count=3)
    write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_SH_DC, **arrays)
    raw = (tmp_path / "a.ply").read_bytes()
    stripped = b"\n".join(
        line for line in raw.split(b"\n") if not line.startswith(b"comment convexwarp")
    )
    (tmp_path / "b.ply").write_bytes(stripped)
    back = read_splat_ply(tmp_path / "b.ply")
    assert back["color_convention"] == COLOR_SH_DC
    assert back["color_convention_declared"] is False
    np.testing.assert_array_equal(back["means_splat_m"], arrays["means_splat_m"])


def test_colour_convention_must_be_stated(tmp_path):
    arrays = make_arrays(count=3)
    with pytest.raises(TypeError):
        write_splat_ply(tmp_path / "a.ply", **arrays)
    with pytest.raises(ValueError, match="color_convention"):
        write_splat_ply(tmp_path / "a.ply", color_convention="srgb", **arrays)


def test_nonpositive_scale_is_rejected(tmp_path):
    arrays = make_arrays(count=3)
    arrays["scales_m"] = arrays["scales_m"].copy()
    arrays["scales_m"][1, 0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        write_splat_ply(tmp_path / "a.ply", color_convention=COLOR_SH_DC, **arrays)
