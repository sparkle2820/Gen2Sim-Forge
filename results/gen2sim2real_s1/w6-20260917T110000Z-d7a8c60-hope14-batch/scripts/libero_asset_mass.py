#!/usr/bin/env python3
"""The mass a LIBERO asset actually has once a task scene is built.

An asset MJCF under ``libero/libero/assets/`` can be compiled on its own, and
``mjModel.body_mass.sum()`` then looks like the asset's mass.  It is not the
mass the benchmark simulates.  LIBERO's object XMLs give the **visual** mesh
geom ``density="100"`` alongside the collision primitives, and robosuite's
``MujocoXMLObject`` strips mass from visual geoms when it builds the scene
(``robosuite/models/objects/objects.py``: the visual copy is written with
``group=1``, ``conaffinity/contype=0`` and no mass).  So the standalone compile
counts the visual mesh once more than the scene does.

Measured on the box, 2026-09-17, against the models
``warp_vec_env.libero_model_and_inits`` hands the evaluation
(``libero_10`` t0/t3/t6/t7):

    asset               scene        standalone   ratio
    cream_cheese        0.006194     0.012395     2.00
    tomato_sauce        0.026633     0.054483     2.05
    akita_black_bowl    0.005591     0.045900     8.21
    alphabet_soup       0.025850     0.053720     2.08
    basket              0.136110     0.553170     4.06

The ratio is not a constant, so "halve it" is not the fix: it is the visual
mesh's own volume against the collision primitives', which is ~8x for a thin
bowl and ~2x for a box wrapped in boxes.

``simulated_mass_kg`` reproduces the scene number exactly by applying
robosuite's rule to the XML directly: zero the density of every geom that
collides with nothing, then compile.  Doing it through the compiler rather than
by summing volumes keeps MuJoCo's own mass computation -- including its mesh
volume algorithm -- as the single source of truth.

The recompile happens from a temporary directory with the compiler's asset
directories rewritten to absolute paths, not from a temp file beside the
original: the import stage promises never to write to the source tree, and a
probe that quietly breaks that promise is worse than no probe.  MuJoCo's
in-memory ``assets`` dict was the first attempt and cannot be used here -- it
keys by basename and refuses a repeat, while ``bbq_sauce`` legitimately names
two different files ``bbq_sauce_vis.msh``.

Why this module exists rather than the number being read off a scene: a package
is built per asset, and most assets in the library are in no task scene.  The
rule has to be computable from the asset alone.
"""
from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

#: A geom with both of these at "0" touches nothing, so robosuite treats it as
#: visual-only and gives it no mass.  MuJoCo's own defaults are contype=1 and
#: conaffinity=1, i.e. a geom that says nothing does collide -- which is why
#: this cannot key off `group`, nor off `contype` alone.
_VISUAL_CONTYPE = "0"
_VISUAL_CONAFFINITY = "0"

#: ``<compiler>`` attributes that prefix an asset's ``file``, and what they
#: default to when absent (MuJoCo resolves against the XML's own directory).
_ASSET_DIR_ATTRS = ("meshdir", "texturedir", "assetdir")


def is_visual_only(geom: ET.Element) -> bool:
    return (geom.get("contype", "1") == _VISUAL_CONTYPE
            and geom.get("conaffinity", "1") == _VISUAL_CONAFFINITY)


def strip_visual_mass(tree: ET.ElementTree) -> tuple[ET.ElementTree, list[str]]:
    """Zero every visual-only geom's mass contribution, in place.

    Returns the tree and the names (or an index label when unnamed) of the
    geoms it touched, so a caller can record what the rule did instead of
    trusting that it did the right thing.
    """
    stripped: list[str] = []
    for i, geom in enumerate(tree.getroot().iter("geom")):
        if not is_visual_only(geom):
            continue
        geom.set("density", "0")
        geom.attrib.pop("mass", None)
        stripped.append(geom.get("name") or f"<geom #{i} type={geom.get('type')}>")
    return tree, stripped


def absolutise_asset_dirs(tree: ET.ElementTree, src_dir: Path) -> list[str]:
    """Point the compiler's asset directories at the ORIGINAL asset directory.

    The stripped model is compiled from a temporary directory, so every
    relative ``meshdir``/``texturedir``/``assetdir`` -- including the implicit
    "next to the XML" -- has to be made absolute first, or the compiler looks
    for the meshes beside the temp file and fails.

    Returns the attributes it set, so a caller can record it.
    """
    root = tree.getroot()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler")
        root.insert(0, comp)
    touched = []
    for attr in _ASSET_DIR_ATTRS:
        current = comp.get(attr)
        if attr == "assetdir" and current is None:
            continue  # only rewrite assetdir when the XML actually uses it
        resolved = (src_dir / current) if current else src_dir
        comp.set(attr, str(resolved.resolve()))
        touched.append(attr)
    return touched


def simulated_mass_kg(mjcf_path: str | Path) -> dict[str, Any]:
    """Mass, centre of mass and inertia as a task scene would simulate them.

    Compiles twice: once as written (``standalone_mass_kg``, what an earlier
    version of this pipeline recorded into three asset packages) and once with
    visual geoms stripped (``mass_kg``, what the scene simulates).  Both are
    returned because the difference is the finding, and a package that records
    only the corrected number cannot be checked against the one it replaced.

    ``com`` and ``inertia_diag`` come FROM THE STRIPPED COMPILE: an inertia read
    off the standalone model is wrong in the same way and by a different factor,
    since the visual mesh is distributed differently from the collision
    primitives.
    """
    import mujoco  # imported here so the module can be read without MuJoCo

    path = Path(mjcf_path)
    standalone = mujoco.MjModel.from_xml_path(str(path))
    tree = ET.parse(path)
    tree, stripped = strip_visual_mass(tree)
    dirs = absolutise_asset_dirs(tree, path.parent)
    with tempfile.TemporaryDirectory(prefix="libero_mass_") as work:
        probe = Path(work) / path.name
        tree.write(probe)
        model = mujoco.MjModel.from_xml_path(str(probe))

    # body 0 is the world; a LIBERO asset XML has one object body under it, but
    # sum over all of them so a multi-body asset is not silently truncated.
    total = float(model.body_mass[1:].sum()) if model.nbody > 1 else 0.0
    heaviest = 1 + int(model.body_mass[1:].argmax()) if model.nbody > 1 else 0
    return {
        "mass_kg": total,
        "standalone_mass_kg": float(standalone.body_mass[1:].sum()),
        "ratio_standalone_over_simulated": (
            float(standalone.body_mass[1:].sum() / total) if total > 0 else float("inf")),
        "com": [float(v) for v in model.body_ipos[heaviest]],
        "inertia_diag": [float(v) for v in model.body_inertia[heaviest]],
        "body_masses": {
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"<body {b}>"):
            float(model.body_mass[b]) for b in range(1, model.nbody)},
        "visual_geoms_stripped": stripped,
        "rule": ("robosuite MujocoXMLObject: a geom with contype=0 and "
                 "conaffinity=0 is visual-only and carries no mass; density "
                 "zeroed and the model recompiled out-of-tree"),
        "compiler_dirs_absolutised": dirs,
        "mjcf": str(path),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mjcf", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = [simulated_mass_kg(p) for p in args.mjcf]
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print("%-44s %12s %12s %6s %s" % (
            "mjcf", "simulated", "standalone", "ratio", "stripped"))
        for r in rows:
            print("%-44s %12.6f %12.6f %6.2f %d" % (
                Path(r["mjcf"]).name, r["mass_kg"], r["standalone_mass_kg"],
                r["ratio_standalone_over_simulated"], len(r["visual_geoms_stripped"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
