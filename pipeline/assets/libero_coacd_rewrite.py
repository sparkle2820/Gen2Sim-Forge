#!/usr/bin/env python3
"""Rebuild a LIBERO object's collision geoms from its *visual* mesh with CoACD.

The factory rule this enforces was the hardest-won of the Gen2Sim2Real round:
**collision is decomposed from the mesh the policy sees.**  Taking hulls from any
other geometry while the visual stays put (condition D4c) dropped success to 5/30,
because the object the policy saw and the one it touched no longer coincided
(decision.md §51).

Visual meshes are brought into metres with their own ``scale`` (``wine_bottle``
mixes 0.505 and 0.5 in one file) and merged; the hulls are written as OBJ with
``scale="1 1 1"``.  Collision geoms keep the original ``solimp/solref/density/
friction`` of the first collision geom they replace; mass is pinned afterwards
(``libero_visual_swap.pin_mass``).

CoACD settings are the "standard" tier of the lateral line's 41-asset sweep
(normalised threshold 0.05, at most 42 hulls, MCTS 5/40/250).  CoACD is only
reproducible single-threaded (x4 round), so ``OMP_NUM_THREADS`` must be ``"1"``
when the library loads; ``rewrite_many`` gets its throughput by running objects
in parallel *processes* instead -- 18 objects in ~10 min on 8 workers, identical
hull counts across three builds (§61).

Welding here uses ``merge_tex=True`` on purpose: collision only needs positions,
and welding seam duplicates makes the mesh closed.  The visual path must never do
this (``libero_visual_swap``).
"""
from __future__ import annotations

import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()  # noqa: E702

from libero_msh import read_msh  # noqa: E402

#: The "standard" tier (D17/D20/D21).  ``threshold`` is normalised (real_metric=False).
STANDARD_COACD = dict(threshold=0.05, real_metric=False, merge=True, max_convex_hull=42,
                      mcts_max_depth=5, mcts_nodes=40, mcts_iterations=250, pca=True,
                      preprocess_resolution=50, resolution=2000)

COLLISION_DIR = "collision_coacd"


def require_single_thread() -> None:
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("CoACD is reproducible only with OMP_NUM_THREADS=1 set before it loads")


def visual_mesh_of(xml_path: str | Path) -> trimesh.Trimesh | None:
    """All ``group=1`` mesh geoms of the object, each at its own scale/pos, in metres."""
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") != "mesh" or g.get("group") != "1":
            continue
        a = assets.get(g.get("mesh"))
        if a is None or not (xml_path.parent / a.get("file", "")).exists():
            continue
        p = xml_path.parent / a.get("file")
        if p.suffix == ".msh":
            o = read_msh(p)
            m = trimesh.Trimesh(np.asarray(o["vert"], float), np.asarray(o["face"]), process=False)
        else:
            m = trimesh.load(p, force="mesh", process=False)
        m.apply_scale([float(x) for x in a.get("scale", "1 1 1").split()])
        if g.get("pos"):
            m.apply_translation([float(x) for x in g.get("pos").split()])
        pieces.append(m)
    if not pieces:
        return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def coacd_parts(mesh: trimesh.Trimesh, *, seed: int = 0, **overrides) -> list[tuple[np.ndarray, np.ndarray]]:
    require_single_thread()
    import coacd

    m = mesh.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
    return coacd.run_coacd(cm, seed=seed, **{**STANDARD_COACD, **overrides})


@dataclass(frozen=True)
class RewriteResult:
    xml: str
    hulls: int | None
    removed: int
    seconds: float
    note: str = ""


def rewrite_object_xml(xml_path: str | Path, *, seed: int = 0, **overrides) -> RewriteResult:
    """Replace the object's ``group=0`` geoms by CoACD hulls of its visual mesh."""
    t0 = time.time()
    xml_path = Path(xml_path)
    base = xml_path.stem
    vis = visual_mesh_of(xml_path)
    if vis is None:
        return RewriteResult(str(xml_path), None, 0, 0.0, "no visual mesh")
    tree = ET.parse(xml_path); root = tree.getroot()
    proto = next((dict(g.attrib) for b in root.iter("body") for g in b.findall("geom")
                  if g.get("group") == "0"), None)
    if proto is None:
        return RewriteResult(str(xml_path), None, 0, 0.0, "no group=0 collision geom")
    target = next((b for b in root.iter("body")
                   if b.get("name") == "object" or any(x.get("group") == "1" for x in b.findall("geom"))),
                  None)
    if target is None:
        return RewriteResult(str(xml_path), None, 0, 0.0, "no body carrying the visual geom")

    parts = coacd_parts(vis, seed=seed, **overrides)
    outdir = xml_path.parent / COLLISION_DIR
    outdir.mkdir(exist_ok=True)
    names = []
    for i, (V, F) in enumerate(parts):
        nm = f"{base}_coacd_{i}"
        trimesh.Trimesh(np.asarray(V), np.asarray(F), process=False).export(outdir / f"{nm}.obj")
        names.append(nm)
    asset = root.find("asset")
    for m in list(asset.findall("mesh")):
        if m.get("name", "").startswith(base + "_coacd_"):
            asset.remove(m)
    for nm in names:
        ET.SubElement(asset, "mesh", {"file": f"{COLLISION_DIR}/{nm}.obj", "name": nm, "scale": "1 1 1"})
    removed = 0
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("group") == "0":
                b.remove(g); removed += 1
    keep = {k: proto[k] for k in ("solimp", "solref", "density", "friction") if k in proto}
    for nm in names:
        ET.SubElement(target, "geom", {**keep, "type": "mesh", "mesh": nm, "group": "0",
                                       "rgba": "0.8 0.8 0.8 0.0"})
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return RewriteResult(str(xml_path), len(names), removed, round(time.time() - t0, 1))


def _worker(xml: str, seed: int) -> RewriteResult:
    return rewrite_object_xml(xml, seed=seed)


def rewrite_many(xml_paths, *, workers: int = 8, seed: int = 0) -> list[RewriteResult]:
    """One single-threaded CoACD per process, objects in parallel; results in input order."""
    require_single_thread()
    xml_paths = [str(p) for p in xml_paths]
    out: dict[str, RewriteResult] = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_worker, x, seed): x for x in xml_paths}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return [out[x] for x in xml_paths]
