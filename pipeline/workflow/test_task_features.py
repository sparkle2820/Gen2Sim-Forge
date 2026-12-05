import numpy as np
import pytest
from workflow.task_features import signed_edge_margin, support_hull


def test_support_polygon_and_signed_edge_clearance():
    points = np.array([[1,1],[-1,-1],[1,-1],[-1,1],[0,0],[1,1]])
    hull = support_hull(points)
    assert len(hull) == 4
    assert signed_edge_margin(hull, np.array([0,0])) == pytest.approx(1.)
    assert signed_edge_margin(hull, np.array([1.5,0])) == pytest.approx(-.5)
    assert signed_edge_margin(hull, np.array([1,0])) == pytest.approx(0.)


def test_line_support_is_explicitly_underdetermined():
    hull = support_hull(np.array([[0,0],[1,0],[2,0]]))
    assert len(hull) == 2
    assert signed_edge_margin(hull, np.array([0,0])) is None
