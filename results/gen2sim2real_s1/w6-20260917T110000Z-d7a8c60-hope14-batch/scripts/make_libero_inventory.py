#!/usr/bin/env python3
"""Build a Stage-1A asset inventory for a whole LIBERO family.

Until W6 an inventory was written by hand, one asset at a time, and every
field in it was a claim somebody typed: the mesh path, the MJCF scale, the
geometry hash.  That does not survive fourteen assets -- not because it is slow
but because a typed scale is wrong silently, and the import's identity bridge
then reports a mismatch on an asset that is fine.

So this resolves every mechanical field from the files themselves:

  mjcf_path             <family>/<name>/<name>.xml
  mesh_path             the source OBJ, when the asset ships one.  LIBERO's
                        MJCFs reference a compiled ``.msh``; some directories
                        also carry the OBJ it was built from and some do not
                        (``cookies``).  Absent is recorded as absent -- the
                        import then reports SOURCE_OBJ_ABSENT rather than
                        bridging against a file it cannot read.
  texture_path          the ``<texture file=...>`` the MJCF names
  mjcf_mesh_scale       read off the ``<mesh>`` element the VISUAL geom uses,
                        not off the first mesh in the file.  ``bbq_sauce``
                        declares two meshes with the same name and different
                        scales, so "the first one" is a coin flip.
  candidate_geometry_hash   asset_registry.geometry_hash of that OBJ
  simulated_mass_kg     libero_asset_mass: what a task scene actually simulates
  task_references       how many BDDL files in each suite name this object

Everything a human must decide -- which assets are in the batch, what id each
one carries, and what the import must preserve -- comes from the family catalog
instead, because those are judgements and judgements belong in a reviewed file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup_remote  # noqa: E402

setup_remote()

from asset_registry import geometry_hash  # noqa: E402

SCHEMA = "asset_inventory_v1_addendum"
#: Preference order for the source OBJ: the HOPE family uses both spellings.
_OBJ_CANDIDATES = ("textured.obj", "{name}.obj")
#: Suites whose BDDL files are counted for `task_references`.
_SUITES = ("libero_10", "libero_90", "libero_spatial", "libero_object", "libero_goal")


def visual_mesh_scale(mjcf: Path) -> tuple[list[float] | None, bool]:
    """The scale of the mesh the VISUAL geom uses, and whether it was ambiguous.

    Ambiguous means several ``<mesh>`` elements share that name with differing
    scales, which ``bbq_sauce`` does.  The last one wins, matching MuJoCo's own
    "later definition replaces earlier" behaviour, and the flag is returned so
    the caller can record that a choice was made.
    """
    root = ET.parse(mjcf).getroot()
    mesh_name = None
    for geom in root.iter("geom"):
        if geom.get("type") == "mesh" and geom.get("contype", "1") == "0":
            mesh_name = geom.get("mesh")
            break
    if mesh_name is None:
        for geom in root.iter("geom"):
            if geom.get("type") == "mesh":
                mesh_name = geom.get("mesh")
                break
    if mesh_name is None:
        return None, False
    scales = [m.get("scale") for m in root.iter("mesh") if m.get("name") == mesh_name]
    parsed = [[float(v) for v in s.split()] for s in scales if s]
    if not parsed:
        return [1.0, 1.0, 1.0], False
    return parsed[-1], len({tuple(p) for p in parsed}) > 1


def texture_path(mjcf: Path) -> str | None:
    root = ET.parse(mjcf).getroot()
    for tex in root.iter("texture"):
        f = tex.get("file")
        if f:
            p = mjcf.parent / f
            return str(p) if p.is_file() else None
    return None


def source_obj(asset_dir: Path) -> str | None:
    for pattern in _OBJ_CANDIDATES:
        p = asset_dir / pattern.format(name=asset_dir.name)
        if p.is_file():
            return str(p)
    return None


def task_references(bddl_root: Path, name: str) -> dict[str, int]:
    """How many BDDL files in each suite name this object.

    Word-bounded so ``salad_dressing`` does not count ``new_salad_dressing``.
    """
    out = {}
    pattern = re.compile(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(name))
    for suite in _SUITES:
        d = bddl_root / suite
        if not d.is_dir():
            continue
        out[suite] = sum(1 for f in d.glob("*.bddl")
                         if pattern.search(f.read_text(errors="ignore")))
    return out


def build(catalog: dict, assets_root: Path, bddl_root: Path | None) -> dict:
    family_dir = assets_root / catalog["family"]
    entries, notes = [], []
    for member in catalog["assets"]:
        name, aid = member["name"], member["id"]
        d = family_dir / name
        mjcf = d / f"{name}.xml"
        if not mjcf.is_file():
            raise SystemExit(f"{aid} {name}: no MJCF at {mjcf}")
        scale, ambiguous = visual_mesh_scale(mjcf)
        obj = source_obj(d)
        entry = {
            "id": aid,
            "candidate_id": name,
            "mesh_path": obj,
            "mjcf_path": str(mjcf),
            "texture_path": texture_path(mjcf),
            "source_family": "LIBERO/%s" % catalog["family"],
            "mjcf_mesh_scale": scale,
            "candidate_geometry_hash": geometry_hash(obj) if obj else None,
            "source_asset_license": "UNDECLARED (LIBERO)",
            "cpu_xml_compile": "NOT_RUN",
        }
        if ambiguous:
            entry["mjcf_mesh_scale_ambiguous"] = True
            notes.append(f"{aid} {name}: several <mesh> elements share the visual "
                         "mesh name with differing scales; the last was taken")
        if obj is None:
            notes.append(f"{aid} {name}: ships no source OBJ, so the import's "
                         "identity bridge will read SOURCE_OBJ_ABSENT")
        if bddl_root is not None:
            entry["task_references"] = task_references(bddl_root, name)
        try:
            from libero_asset_mass import simulated_mass_kg
            m = simulated_mass_kg(mjcf)
            entry["simulated_mass_kg"] = m["mass_kg"]
            entry["standalone_mass_kg"] = m["standalone_mass_kg"]
        except Exception as exc:
            entry["simulated_mass_unavailable"] = f"{type(exc).__name__}: {exc}"
        if "semantic_constraints" in member:
            entry["semantic_constraints"] = member["semantic_constraints"]
        elif not member.get("constraints_are_frozen_in_the_import_module"):
            raise SystemExit(
                f"{aid} {name}: the catalog gives neither semantic_constraints "
                "nor constraints_are_frozen_in_the_import_module")
        entries.append(entry)

    # Duplicate detection over what was actually read, not over what the catalog
    # claims: a catalog note can go stale, a hash cannot.
    by_hash: dict[str, list[str]] = {}
    for e in entries:
        if e["candidate_geometry_hash"]:
            by_hash.setdefault(e["candidate_geometry_hash"], []).append(e["id"])
    duplicates = {h: ids for h, ids in by_hash.items() if len(ids) > 1}
    distinct = len(by_hash) + sum(1 for e in entries if not e["candidate_geometry_hash"])

    return {
        "schema": SCHEMA,
        "family": catalog["family"],
        "catalog": catalog.get("source"),
        "note": (f"{len(entries)} assets of the {catalog['family']} family, "
                 f"{distinct} distinct geometries; built by make_libero_inventory.py"),
        "measured_duplicate_geometry_hashes": duplicates,
        "resolution_notes": notes,
        "assets": entries,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", required=True, help="family catalog JSON")
    ap.add_argument("--assets-root", default=os.environ.get(
        "LIBERO_ASSETS_ROOT",
        os.path.join(os.environ.get("LIBERO_ROOT", "."), "libero", "libero", "assets")))
    ap.add_argument("--bddl-root", default=None,
                    help="BDDL root for task_references; default <LIBERO_ROOT>/libero/libero/bddl_files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    bddl = args.bddl_root
    if bddl is None:
        guess = Path(os.environ.get("LIBERO_ROOT", ".")) / "libero" / "libero" / "bddl_files"
        bddl = str(guess) if guess.is_dir() else None
    inv = build(catalog, Path(args.assets_root), Path(bddl) if bddl else None)
    Path(args.out).write_text(json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8")
    print("%s: %d assets -> %s" % (inv["family"], len(inv["assets"]), args.out))
    for e in inv["assets"]:
        refs = e.get("task_references", {})
        print("  %-4s %-22s scale=%-22s obj=%-5s mass=%s  refs %s" % (
            e["id"], e["candidate_id"], e["mjcf_mesh_scale"], bool(e["mesh_path"]),
            ("%.6f" % e["simulated_mass_kg"]) if "simulated_mass_kg" in e else "-",
            {k: v for k, v in refs.items() if v}))
    for n in inv["resolution_notes"]:
        print("  note: %s" % n)
    if inv["measured_duplicate_geometry_hashes"]:
        print("  duplicate geometry: %s" % inv["measured_duplicate_geometry_hashes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
