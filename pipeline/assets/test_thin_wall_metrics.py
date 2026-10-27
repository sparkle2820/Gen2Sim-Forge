"""Portable H1 route helper measures local wall thickness on a closed slab."""
import os
import sys
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thin_wall_metrics import local_thickness


def test_closed_slab_thickness_is_measured_in_mesh_units():
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 0.02])
    points = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    thickness, stats = local_thickness(mesh, points, normals)
    np.testing.assert_allclose(thickness, 0.02, atol=2 * stats["epsilon_m"])
    assert stats["nan_frac"] == 0.0
