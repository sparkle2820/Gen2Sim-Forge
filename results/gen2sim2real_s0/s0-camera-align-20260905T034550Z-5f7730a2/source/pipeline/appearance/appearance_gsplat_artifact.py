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
