#!/usr/bin/env python3
"""Readable NumPy oracle for appearance-frame rigid transforms.

``T_A_B`` maps homogeneous column coordinates from frame B into frame A.  The
runtime and renderer adapters may use faster representations, but they must agree
with this CPU-only boundary.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def as_rigid_transform(value: Any, *, name: str = "transform") -> np.ndarray:
    """Validate and freeze one SE(3) matrix under the public ``T_A_B`` convention."""
    try:
        matrix = np.asarray(value, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 4x4 rigid transform") from exc
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4); got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9, rtol=0.0):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")

    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=1e-7):
        raise ValueError(f"{name} rotation must be orthonormal; scale and shear are forbidden")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-7, rtol=1e-7):
        raise ValueError(
            f"{name} rotation determinant must be +1; reflections are forbidden "
            f"(got {determinant:.9g})"
        )
    matrix.setflags(write=False)
    return matrix


def compose_rigid_transforms(
    T_A_B: Any,
    T_B_C: Any,
    *,
    left_name: str = "T_A_B",
    right_name: str = "T_B_C",
    result_name: str = "T_A_C",
) -> np.ndarray:
    """Return ``T_A_B @ T_B_C == T_A_C`` after validating both operands."""
    left = as_rigid_transform(T_A_B, name=left_name)
    right = as_rigid_transform(T_B_C, name=right_name)
    return as_rigid_transform(left @ right, name=result_name)


def invert_rigid_transform(
    T_A_B: Any,
    *,
    name: str = "T_A_B",
    result_name: str = "T_B_A",
) -> np.ndarray:
    """Return the rigid inverse using ``R.T`` and ``-R.T @ t`` explicitly."""
    matrix = as_rigid_transform(T_A_B, name=name)
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return as_rigid_transform(inverse, name=result_name)
