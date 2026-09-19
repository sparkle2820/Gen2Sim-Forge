"""`mesh_weld` has to close a UV-split mesh and leave a genuinely open one open."""
from __future__ import annotations

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from mesh_weld import load_welded, topology, weld  # noqa: E402


def _box():
    return trimesh.creation.box(extents=(1.0, 1.0, 1.0))


def _split_every_face(m):
    """Rebuild the mesh with per-face vertices: the extreme of what a UV export does."""
    v = m.vertices[m.faces].reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def test_unwelded_box_reads_as_open_and_welds_shut():
    soup = _split_every_face(_box())
    before = topology(soup)
    assert not before["watertight"]
    assert before["boundary_edges"] > 0, "a per-face soup must show boundary edges"
    after = topology(weld(soup))
    assert after["watertight"]
    assert after["boundary_edges"] == 0
    assert after["euler"] == 2, "a closed box is genus 0"
    assert after["faces"] == before["faces"], "welding merges vertices, not faces"


def test_weld_does_not_move_vertices():
    soup = _split_every_face(_box())
    before = np.asarray(soup.vertices).copy()
    welded = weld(soup)
    # every surviving coordinate must be one that was already there
    assert np.isin(np.asarray(welded.vertices).round(12),
                   before.round(12)).all()
    assert abs(abs(welded.volume) - 1.0) < 1e-9


def test_a_genuinely_open_mesh_stays_open():
    box = _box()
    keep = np.ones(len(box.faces), dtype=bool)
    keep[0] = keep[1] = False          # remove one square face: a real hole
    holed = box.copy()
    holed.update_faces(keep)
    holed.remove_unreferenced_vertices()
    after = topology(weld(_split_every_face(holed)))
    assert not after["watertight"]
    assert after["boundary_edges"] == 4, "the hole's rim survives welding"


def test_topology_reports_nonmanifold_edges():
    box = _box()
    # glue an extra triangle onto an existing edge: that edge now has three faces
    extra = trimesh.Trimesh(
        vertices=np.vstack([box.vertices[box.faces[0]], [[2.0, 2.0, 2.0]]]),
        faces=np.array([[0, 1, 3]]), process=False)
    fused = trimesh.util.concatenate([box, extra])
    t = topology(weld(fused))
    assert t["nonmanifold_edges"] >= 1


def test_load_welded_round_trip(tmp_path):
    soup = _split_every_face(_box())
    p = tmp_path / "soup.obj"
    soup.export(p)
    assert topology(load_welded(p))["watertight"]


def test_load_welded_rejects_a_file_with_no_triangles(tmp_path):
    p = tmp_path / "empty.obj"
    p.write_text("# no geometry\n")
    with pytest.raises(Exception):
        load_welded(p)
