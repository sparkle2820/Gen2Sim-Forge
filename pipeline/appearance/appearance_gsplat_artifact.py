#!/usr/bin/env python3
"""Strict CPU decoder for the project-owned ``gsplat_npz_v1`` format.

The file stores activated, metric Gaussian parameters.  It deliberately does
not guess PLY producer conventions (log-scales, opacity logits, quaternion
order, or SH layout).  CUDA renderers consume this validated value object; they
do not parse arbitrary producer output themselves.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


GSPLAT_NPZ_V1 = "gsplat_npz_v1"
GSPLAT_NPZ_V1_FIELDS = frozenset({
    "means_splat_m",
    "quats_wxyz",
    "scales_m",
    "opacities",
    "sh_coefficients",
})


def file_sha256(path: str | Path) -> str:
    """Return the digest of the exact artifact bytes."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"cannot read gsplat artifact {path!s}: {exc}") from exc
    return digest.hexdigest()


def _expected_sha256(value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64 \
            or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("expected_sha256 must be exactly 64 lowercase hexadecimal characters")
    return value


def _optional_nonnegative_int(name: str, value: Optional[int]) -> Optional[int]:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a non-negative integer or None")
    return value


def _float32_array(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.dtype(np.float32):
        raise ValueError(f"{name} must have exact dtype float32; got {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    owned = array.copy()
    owned.setflags(write=False)
    return owned


@dataclass(frozen=True, eq=False)
class GsplatArtifact:
    """Validated, owned Gaussian arrays in metres and gsplat conventions."""

    means_splat_m: np.ndarray
    quats_wxyz: np.ndarray
    scales_m: np.ndarray
    opacities: np.ndarray
    sh_coefficients: np.ndarray
    sha256: str
    point_count: int
    sh_degree: int
    # set by load_gsplat_npz; None when the file predates the colour contract
    color_encoding: Optional[str] = None
    color_encoding_declared: bool = False
    schema: str = GSPLAT_NPZ_V1


def _validate_arrays(payload: dict[str, Any], *, sha256: str) -> GsplatArtifact:
    means = _float32_array("means_splat_m", payload["means_splat_m"])
    quats = _float32_array("quats_wxyz", payload["quats_wxyz"])
    scales = _float32_array("scales_m", payload["scales_m"])
    opacities = _float32_array("opacities", payload["opacities"])
    sh = _float32_array("sh_coefficients", payload["sh_coefficients"])

    if means.ndim != 2 or means.shape[1:] != (3,) or means.shape[0] == 0:
        raise ValueError("means_splat_m must have shape [G,3] with G > 0")
    point_count = int(means.shape[0])
    expected_shapes = {
        "quats_wxyz": (point_count, 4),
        "scales_m": (point_count, 3),
        "opacities": (point_count,),
    }
    for name, shape in expected_shapes.items():
        if payload[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}; got {payload[name].shape}")
    if sh.ndim != 3 or sh.shape[0] != point_count or sh.shape[2] != 3:
        raise ValueError(
            "sh_coefficients must have shape [G,(degree+1)^2,3] matching means_splat_m"
        )
    coefficient_count = int(sh.shape[1])
    root = math.isqrt(coefficient_count)
    if coefficient_count == 0 or root * root != coefficient_count:
        raise ValueError("sh_coefficients axis 1 must equal (degree+1)^2")
    sh_degree = root - 1

    quaternion_norms = np.linalg.norm(quats.astype(np.float64), axis=1)
    if not np.allclose(quaternion_norms, 1.0, atol=1e-4, rtol=0.0):
        raise ValueError("quats_wxyz must contain unit quaternions within atol=1e-4")
    if np.any(scales <= 0.0):
        raise ValueError("scales_m must be strictly positive activated scales")
    if np.any(opacities < 0.0) or np.any(opacities > 1.0):
        raise ValueError("opacities must be activated values in [0,1]")

    return GsplatArtifact(
        means_splat_m=means,
        quats_wxyz=quats,
        scales_m=scales,
        opacities=opacities,
        sh_coefficients=sh,
        sha256=sha256,
        point_count=point_count,
        sh_degree=sh_degree,
    )


def load_gsplat_npz_v1(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_point_count: Optional[int] = None,
    expected_sh_degree: Optional[int] = None,
) -> GsplatArtifact:
    """Decode exact canonical arrays and reject unknown producer semantics."""
    expected_sha256 = _expected_sha256(expected_sha256)
    expected_point_count = _optional_nonnegative_int(
        "expected_point_count", expected_point_count
    )
    expected_sh_degree = _optional_nonnegative_int("expected_sh_degree", expected_sh_degree)
    observed_sha256 = file_sha256(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"gsplat artifact sha256 mismatch: expected={expected_sha256}, "
            f"observed={observed_sha256}"
        )

    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            observed_fields = archive.files
            if len(observed_fields) != len(set(observed_fields)):
                raise ValueError("gsplat artifact contains duplicate array names")
            missing = sorted(GSPLAT_NPZ_V1_FIELDS - set(observed_fields))
            unknown = sorted(set(observed_fields) - GSPLAT_NPZ_V1_FIELDS)
            if missing or unknown:
                raise ValueError(
                    f"gsplat_npz_v1 field mismatch: missing={missing}, unknown={unknown}"
                )
            payload = {name: archive[name] for name in GSPLAT_NPZ_V1_FIELDS}
    except (OSError, EOFError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("gsplat_npz_v1 field mismatch"):
            raise
        raise ValueError(f"cannot decode gsplat_npz_v1 artifact {path!s}: {exc}") from exc

    artifact = _validate_arrays(payload, sha256=observed_sha256)
    if expected_point_count is not None and artifact.point_count != expected_point_count:
        raise ValueError(
            f"point_count mismatch: expected={expected_point_count}, "
            f"observed={artifact.point_count}"
        )
    if expected_sh_degree is not None and artifact.sh_degree != expected_sh_degree:
        raise ValueError(
            f"sh_degree mismatch: expected={expected_sh_degree}, observed={artifact.sh_degree}"
        )
    return artifact


def write_gsplat_npz_v1(path: str | Path, **arrays: Any) -> str:
    """Write one already-canonical artifact without overwriting existing evidence."""
    output = Path(path)
    if set(arrays) != GSPLAT_NPZ_V1_FIELDS:
        missing = sorted(GSPLAT_NPZ_V1_FIELDS - set(arrays))
        unknown = sorted(set(arrays) - GSPLAT_NPZ_V1_FIELDS)
        raise ValueError(f"gsplat_npz_v1 field mismatch: missing={missing}, unknown={unknown}")
    _validate_arrays(dict(arrays), sha256="0" * 64)
    try:
        with output.open("xb") as stream:
            np.savez(stream, **{name: arrays[name] for name in sorted(arrays)})
    except OSError as exc:
        raise ValueError(f"cannot create gsplat artifact {output}: {exc}") from exc
    return file_sha256(output)


# --- colour encoding: the field v1 never had -------------------------------
#
# `gsplat_npz_v1` stores an array called `sh_coefficients` and nothing that says
# what the numbers in it MEAN.  Two producers in this repo filled it differently:
#
#   s0_gsplat_alignment  writes real spherical-harmonic DC coefficients and
#                        reads them back by passing `sh_degree` to gsplat;
#   stage1a_gs_r0        writes the literal linear RGB it trained, because
#                        gsplat treats an [N,3] `colors` tensor as direct RGB
#                        and never evaluates an SH basis.
#
# Both files are called `gsplat_npz_v1`, so a consumer that picked one
# interpretation would silently render the other producer's asset in the wrong
# colours -- `0.5 + C0*x` against `x` is a large, plausible-looking error.  An
# external audit confirmed the two decodings differ substantially on the real
# A01/A04 parameters.
#
# v2 adds one required field.  It is not a default and not inferred: a v1 file
# carries no answer, so the unified loader makes the CALLER state the
# assumption, and records that it was an assumption.
COLOR_DIRECT_RGB = "direct_linear_rgb"
COLOR_SH_DC = "sh_dc"
COLOR_ENCODINGS = (COLOR_DIRECT_RGB, COLOR_SH_DC)

GSPLAT_NPZ_V2 = "gsplat_npz_v2"
_COLOR_FIELD = "color_encoding"
GSPLAT_NPZ_V2_FIELDS = frozenset(GSPLAT_NPZ_V1_FIELDS | {_COLOR_FIELD})


def _check_color_encoding(value: Any) -> str:
    text = value.item() if hasattr(value, "item") else value
    if isinstance(text, bytes):
        text = text.decode("ascii")
    if text not in COLOR_ENCODINGS:
        raise ValueError(
            "color_encoding must be one of %r; got %r" % (list(COLOR_ENCODINGS), text))
    return str(text)


def write_gsplat_npz_v2(path: str | Path, *, color_encoding: str, **arrays: Any) -> str:
    """Write an artifact that says what its colour numbers mean.

    ``color_encoding`` is keyword-only and required; there is no default,
    because a default is exactly how v1 lost the information.
    """
    encoding = _check_color_encoding(color_encoding)
    output = Path(path)
    if set(arrays) != GSPLAT_NPZ_V1_FIELDS:
        missing = sorted(GSPLAT_NPZ_V1_FIELDS - set(arrays))
        unknown = sorted(set(arrays) - GSPLAT_NPZ_V1_FIELDS)
        raise ValueError(
            "gsplat_npz_v2 field mismatch: missing=%s, unknown=%s" % (missing, unknown))
    _validate_arrays(dict(arrays), sha256="0" * 64)
    payload = {name: arrays[name] for name in sorted(arrays)}
    payload[_COLOR_FIELD] = np.array(encoding)
    try:
        with output.open("xb") as stream:
            np.savez(stream, **payload)
    except OSError as exc:
        raise ValueError("cannot create gsplat artifact %s: %s" % (output, exc)) from exc
    return file_sha256(output)


def load_gsplat_npz(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_point_count: Optional[int] = None,
    expected_sh_degree: Optional[int] = None,
    assume_color_encoding: Optional[str] = None,
) -> GsplatArtifact:
    """The one loader for both versions, with no silent colour guess.

    A v2 file states its encoding and is decoded by it.  A v1 file states
    nothing, so ``assume_color_encoding`` must be supplied explicitly and the
    returned artifact records ``color_encoding_declared = False`` so downstream
    reports can say the interpretation was assumed rather than read.
    """
    expected_sha256 = _expected_sha256(expected_sha256)
    observed_sha256 = file_sha256(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            "gsplat artifact sha256 mismatch: expected=%s, observed=%s"
            % (expected_sha256, observed_sha256))

    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            observed = list(archive.files)
            if len(observed) != len(set(observed)):
                raise ValueError("gsplat artifact contains duplicate array names")
            fields = set(observed)
            if fields == GSPLAT_NPZ_V2_FIELDS:
                schema, declared = GSPLAT_NPZ_V2, True
                encoding = _check_color_encoding(archive[_COLOR_FIELD])
            elif fields == GSPLAT_NPZ_V1_FIELDS:
                schema, declared = "gsplat_npz_v1", False
                if assume_color_encoding is None:
                    raise ValueError(
                        "%s is gsplat_npz_v1 and carries no color_encoding; pass "
                        "assume_color_encoding=%r explicitly -- guessing is what "
                        "v2 exists to prevent" % (path, list(COLOR_ENCODINGS)))
                encoding = _check_color_encoding(assume_color_encoding)
            else:
                raise ValueError(
                    "unrecognised gsplat artifact fields: missing_v2=%s unknown=%s"
                    % (sorted(GSPLAT_NPZ_V2_FIELDS - fields),
                       sorted(fields - GSPLAT_NPZ_V2_FIELDS)))
            payload = {name: archive[name] for name in GSPLAT_NPZ_V1_FIELDS}
    except (OSError, EOFError, ValueError) as exc:
        if isinstance(exc, ValueError) and (
                "color_encoding" in str(exc) or "fields" in str(exc)
                or "duplicate" in str(exc)):
            raise
        raise ValueError("cannot decode gsplat artifact %s: %s" % (path, exc)) from exc

    artifact = _validate_arrays(payload, sha256=observed_sha256)
    if expected_point_count is not None and artifact.point_count != expected_point_count:
        raise ValueError("point_count mismatch: expected=%s, observed=%s"
                         % (expected_point_count, artifact.point_count))
    if expected_sh_degree is not None and artifact.sh_degree != expected_sh_degree:
        raise ValueError("sh_degree mismatch: expected=%s, observed=%s"
                         % (expected_sh_degree, artifact.sh_degree))
    object.__setattr__(artifact, "color_encoding", encoding)
    object.__setattr__(artifact, "color_encoding_declared", declared)
    object.__setattr__(artifact, "schema", schema)
    return artifact


def colors_for_rasterization(artifact: GsplatArtifact):
    """Hand gsplat the tensor that matches this artifact's declared encoding.

    Returns ``(colors, sh_degree)``.  ``sh_degree=None`` means "these are direct
    RGB, pass them as an [N,3] colors tensor"; an integer means "these are SH
    coefficients, pass sh_degree so gsplat evaluates the basis".  Consumers that
    branch on this cannot silently misread either producer.
    """
    encoding = getattr(artifact, "color_encoding", None)
    if encoding is None:
        raise ValueError(
            "artifact has no color_encoding; load it with load_gsplat_npz and "
            "state assume_color_encoding for v1 files")
    if encoding == COLOR_DIRECT_RGB:
        return artifact.sh_coefficients[:, 0, :], None
    return artifact.sh_coefficients, int(artifact.sh_degree)
