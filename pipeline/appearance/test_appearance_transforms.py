#!/usr/bin/env python3
"""NumPy oracle tests for appearance, object, and camera rigid transforms.

The public convention is ``T_A_B``: homogeneous column vectors act on the left,
so the matrix maps coordinates expressed in frame B into frame A.  Literal axis
cases keep the oracle independent from any renderer or quaternion helper.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from appearance_transforms import (  # noqa: E402
    as_rigid_transform,
    compose_rigid_transforms,
    invert_rigid_transform,
)


def _T_A_B() -> list[list[float]]:
    """Rz(+90 degrees), with B's origin at [1, 2, 3] in A."""
    return [
        [0.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_T_A_B_maps_B_column_coordinates_into_A():
    """One literal distinguishes column/row, R/R.T, and the translation slot."""
    T_A_B = as_rigid_transform(_T_A_B(), name="T_A_B")

    point_A = T_A_B @ np.array([1.0, 0.0, 0.0, 1.0])
    vector_A = T_A_B @ np.array([1.0, 0.0, 0.0, 0.0])

    np.testing.assert_array_equal(point_A, [1.0, 3.0, 3.0, 1.0])
    np.testing.assert_array_equal(vector_A, [0.0, 1.0, 0.0, 0.0])


def _invalid_transforms():
    nonfinite = np.eye(4)
    nonfinite[0, 3] = np.nan
    wrong_bottom_row = np.eye(4)
    wrong_bottom_row[3, 0] = 1.0
    scale = np.diag([2.0, 1.0, 1.0, 1.0])
    shear = np.eye(4)
    shear[0, 1] = 0.25
    reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
    return [
        pytest.param(np.eye(3), id="wrong-shape"),
        pytest.param(nonfinite, id="nonfinite"),
        pytest.param(wrong_bottom_row, id="wrong-bottom-row"),
        pytest.param(scale, id="scale"),
        pytest.param(shear, id="shear"),
        pytest.param(reflection, id="single-axis-reflection"),
    ]


@pytest.mark.parametrize("value", _invalid_transforms())
def test_non_SE3_matrices_are_refused(value):
    """Finite shape is insufficient: scale, shear, and reflections alter geometry."""
    with pytest.raises(ValueError, match="T_bad"):
        as_rigid_transform(value, name="T_bad")


def test_world_object_then_object_splat_composition_order():
    """A body-local splat must rotate with that body, not translate in world axes."""
    T_world_object = [
        [0.0, -1.0, 0.0, 10.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    T_object_splat = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    T_world_splat = compose_rigid_transforms(
        T_world_object,
        T_object_splat,
        left_name="T_world_object",
        right_name="T_object_splat",
        result_name="T_world_splat",
    )

    np.testing.assert_array_equal(T_world_splat[:3, 3], [10.0, 1.0, 0.0])


def test_inverse_has_literal_rotation_translation_and_round_trip():
    """The oracle uses ``R.T`` and ``-R.T @ t`` rather than a guessed sign."""
    T_A_B = as_rigid_transform(_T_A_B(), name="T_A_B")

    T_B_A = invert_rigid_transform(T_A_B, name="T_A_B", result_name="T_B_A")

    expected = np.array([
        [0.0, 1.0, 0.0, -2.0],
        [-1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, -3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    np.testing.assert_array_equal(T_B_A, expected)
    np.testing.assert_allclose(T_B_A @ T_A_B, np.eye(4), atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(T_A_B @ T_B_A, np.eye(4), atol=1e-12, rtol=0.0)
