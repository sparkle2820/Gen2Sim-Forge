#!/usr/bin/env python3
"""CPU tests for the canonical artifact boundary used before any CUDA render."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from appearance_gsplat_artifact import (  # noqa: E402
    file_sha256,
    load_gsplat_npz_v1,
    write_gsplat_npz_v1,
)


def _arrays(point_count: int = 3, sh_degree: int = 0) -> dict:
    return {
        "means_splat_m": np.arange(point_count * 3, dtype=np.float32).reshape(point_count, 3),
        "quats_wxyz": np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (point_count, 1)),
        "scales_m": np.full((point_count, 3), 0.01, dtype=np.float32),
        "opacities": np.full(point_count, 0.9, dtype=np.float32),
        "sh_coefficients": np.zeros(
            (point_count, (sh_degree + 1) ** 2, 3), dtype=np.float32
        ),
    }


def _write(tmp_path, arrays=None):
    path = tmp_path / "candidate.npz"
    digest = write_gsplat_npz_v1(path, **(_arrays() if arrays is None else arrays))
    return path, digest


def test_canonical_round_trip_owns_readonly_arrays_and_preserves_shape(tmp_path):
    """A decoder result cannot change when caller or archive buffers are mutated."""
    arrays = _arrays(point_count=4, sh_degree=2)
    path, digest = _write(tmp_path, arrays)
    artifact = load_gsplat_npz_v1(
        path,
        expected_sha256=digest,
        expected_point_count=4,
        expected_sh_degree=2,
    )

    arrays["means_splat_m"][0, 0] = 999.0

    assert artifact.point_count == 4
    assert artifact.sh_degree == 2
    assert artifact.sha256 == digest == file_sha256(path)
    assert artifact.means_splat_m[0, 0] == 0.0
    for value in (
        artifact.means_splat_m,
        artifact.quats_wxyz,
        artifact.scales_m,
        artifact.opacities,
        artifact.sh_coefficients,
    ):
        assert value.flags.owndata
        assert not value.flags.writeable


def test_decoder_rejects_bytes_that_do_not_match_the_expected_digest(tmp_path):
    """A plausible path is not identity; exact immutable bytes must agree."""
    path, _ = _write(tmp_path)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_gsplat_npz_v1(path, expected_sha256="f" * 64)


@pytest.mark.parametrize("field", sorted(_arrays()))
def test_decoder_rejects_every_missing_required_field(tmp_path, field):
    """No producer-specific default may silently fill a missing array."""
    arrays = _arrays()
    del arrays[field]
    path = tmp_path / "bad.npz"
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ValueError, match="field mismatch"):
        load_gsplat_npz_v1(path, expected_sha256=file_sha256(path))


def test_decoder_rejects_unknown_fields(tmp_path):
    """A new schema requires a named migration rather than best-effort parsing."""
    arrays = _arrays()
    arrays["producer_magic"] = np.zeros(1, dtype=np.float32)
    path = tmp_path / "bad.npz"
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ValueError, match=r"unknown=\['producer_magic'\]"):
        load_gsplat_npz_v1(path, expected_sha256=file_sha256(path))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda a: a.__setitem__("means_splat_m", a["means_splat_m"].astype(np.float64)), "dtype"),
        (lambda a: a["means_splat_m"].__setitem__((0, 0), np.nan), "finite"),
        (lambda a: a["quats_wxyz"].__setitem__((0, 0), 2.0), "unit quaternions"),
        (lambda a: a["scales_m"].__setitem__((0, 0), 0.0), "strictly positive"),
        (lambda a: a["opacities"].__setitem__(0, 1.01), r"\[0,1\]"),
        (
            lambda a: a.__setitem__(
                "sh_coefficients", np.zeros((3, 2, 3), dtype=np.float32)
            ),
            r"\(degree\+1\)\^2",
        ),
    ],
)
def test_decoder_rejects_invalid_canonical_arrays(tmp_path, mutation, message):
    """Activated units and layout are checked before a GPU sees the values."""
    arrays = _arrays()
    mutation(arrays)
    path = tmp_path / "bad.npz"
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    with pytest.raises(ValueError, match=message):
        load_gsplat_npz_v1(path, expected_sha256=file_sha256(path))


def test_decoder_checks_manifest_point_count_and_sh_degree(tmp_path):
    """Manifest metadata and decoded array structure must agree bidirectionally."""
    path, digest = _write(tmp_path)
    with pytest.raises(ValueError, match="point_count mismatch"):
        load_gsplat_npz_v1(path, expected_sha256=digest, expected_point_count=4)
    with pytest.raises(ValueError, match="sh_degree mismatch"):
        load_gsplat_npz_v1(path, expected_sha256=digest, expected_sh_degree=1)


def test_writer_refuses_to_overwrite_an_existing_artifact(tmp_path):
    """A rerun cannot silently replace bytes already named by an evidence bundle."""
    path, _ = _write(tmp_path)
    with pytest.raises(ValueError, match="cannot create"):
        write_gsplat_npz_v1(path, **_arrays())
