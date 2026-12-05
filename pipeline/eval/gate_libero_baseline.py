#!/usr/bin/env python3
"""Replay the asset gates on the LIBERO populations that calibrate them.

## Why this is the load-bearing test, not a formality

Six of the eight thresholds were measured ON LIBERO (scale band, margin, resting
penetration, collision/visual offset, friction convention, robosuite sites). Two
were not: `coacd` comes from `docs/06 §3`'s threshold-vs-accuracy sweep, and the
convexity bound is derived from it. So this run asks the one question that makes
every previous verdict meaningful:

    **Does the canonical baseline pass the gates calibrated on the canonical
    baseline?**

If it does not, every YCB and GSO rejection issued so far is suspect, because
the reference the thresholds came from cannot meet them.

## What is measured, and what is deliberately NOT

There are two different populations and they must not be conflated:

* LIBERO's upstream assets calibrate the native structural/physics gates.  They
  run as shipped; no CoACD fidelity verdict is attached to them.
* The four accepted LIBERO CoACD candidates calibrate the 0.0265 fidelity gate.
  Pass those candidate XMLs explicitly with ``--xmls ... --measure-fidelity``.

The first draft applied the CoACD gate to every upstream box proxy.  Alphabet
soup then scored 0.0683 and appeared to invalidate the threshold, but the
threshold provenance is the accepted CoACD candidates, not arbitrary upstream
collision proxies.  That was a denominator/population swap, not a gate result.

Render is intentionally not duplicated here.  Gate 8 is exercised by
``verify_ycb_mjwarp.py``, which measures the LIBERO floor and the candidate in
the same GPU/render rig.  This module handles the seven non-render gates, with
CoACD applicable only in candidate mode.

Boxes are convex and watertight by construction, so `measure_solid_coverage`
takes them directly as parts. `CollisionProvenance.method` is recorded as
`upstream_primitives`, not `coacd` -- the same measurement over a different
producer, and the record has to say which.

⚠ Everything is compared in the COMPILED WORLD frame. MuJoCo translates meshes
to their centre of mass and rotates them onto the principal axes of inertia, so
mesh-local and body-local coordinates do not line up; taking both the visual
mesh and the collision boxes from `data.geom_xpos`/`geom_xmat` after
`mj_forward` is what keeps the two sides in one frame. This repo has already
paid for that mistake twice (the frame gate, then the stage-2 AABB extents).
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import asset_gates as AG

LIBERO_SOLIMP = "0.998 0.998 0.001"
LIBERO_SOLREF = "0.001 1"
OBJ_GROUPS = ("stable_hope_objects", "stable_scanned_objects", "turbosquid_objects")
REGISTRY_MODULES = {
    "hope_objects.py": "stable_hope_objects",
    "google_scanned_objects.py": "stable_scanned_objects",
    "turbosquid_objects.py": "turbosquid_objects",
}


def _decorator_name(node: ast.expr) -> str:
    """Return the final component of a decorator without importing LIBERO."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    return ""


def _default_argument(fn: ast.FunctionDef, name: str):
    positional = list(fn.args.posonlyargs) + list(fn.args.args)
    default_start = len(positional) - len(fn.args.defaults)
    for index, arg in enumerate(positional):
        if arg.arg == name and index >= default_start:
            return fn.args.defaults[index - default_start]
    return None


def discover_registered_xmls(libero_assets: str) -> list[dict]:
    """Resolve the canonical native population from LIBERO's object registry.

    Directory globs include component snippets (for example
    ``moka_pot_handle.xml``), helper sites, and unused assets.  They are useful
    for a source-tree audit, but they are not the population exposed through
    ``get_object_dict()``.  Parse the three registry modules instead of
    importing them so this discovery remains CPU-only and does not depend on a
    working robosuite installation.
    """
    assets = Path(libero_assets).resolve()
    object_modules = assets.parent / "envs" / "objects"
    rows = []
    for module_name, group in REGISTRY_MODULES.items():
        module_path = object_modules / module_name
        tree = ast.parse(module_path.read_text(), filename=str(module_path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            if "register_object" not in {_decorator_name(d) for d in node.decorator_list}:
                continue
            init = next((n for n in node.body
                         if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            default = _default_argument(init, "obj_name") if init is not None else None
            if not isinstance(default, ast.Constant) or not isinstance(default.value, str):
                raise ValueError(
                    f"{module_path}:{node.name} is registered but obj_name has no "
                    "literal default; discovery cannot guess its canonical XML")
            obj_name = default.value
            xml = assets / group / obj_name / f"{obj_name}.xml"
            rows.append({
                "registry_class": node.name,
                "object_name": obj_name,
                "registry_module": str(module_path),
                "source_xml": str(xml),
                "exists": xml.is_file(),
            })
    if not rows:
        raise ValueError(f"no @register_object classes found under {object_modules}")
    paths = [r["source_xml"] for r in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("two registered classes resolve to the same canonical XML")
    return sorted(rows, key=lambda r: (r["source_xml"], r["registry_class"]))


def _signed_volume_if_closed(mesh):
    """A signed-volume orientation verdict is defined only for a closed mesh."""
    return float(mesh.volume) if mesh.is_watertight else None


def build_world(obj_xml: str, out_dir: str, z0: float = 0.20, theta: float = 0.0,
                translation_only: bool = False) -> str:
    """LIBERO object + floor + light + camera, under robosuite's runtime options."""
    import math
    tree = ET.parse(obj_xml)
    root = tree.getroot()
    d = os.path.dirname(os.path.abspath(obj_xml))
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", d); comp.set("texturedir", d); comp.set("angle", "radian")
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("impratio", "20"); opt.set("cone", "elliptic"); opt.set("timestep", "0.002")
    g = 9.81
    opt.set("gravity", f"{g * math.sin(theta):.9f} 0 {-g * math.cos(theta):.9f}")
    wb = root.find("worldbody")
    bodies = wb.findall("body")
    if len(bodies) != 1:
        raise ValueError(f"{len(bodies)} top-level bodies; expected exactly one")
    b = bodies[0]
    # ⚠ LIBERO object bodies carry NO `name` attribute. `b.get("name")` returned
    # None, and `mujoco.mj_name2id(model, mjOBJ_BODY, None)` SEGFAULTS -- the
    # whole run core-dumped before printing a single line. Naming it here is the
    # fix; the crash is worth recording because a missing attribute reaching a
    # C API as None is not a Python error, it is a core dump with no traceback.
    if not b.get("name"):
        b.set("name", "_libero_object")
    b.set("pos", f"0 0 {z0:.6f}")
    for j in list(b.findall("freejoint")) + list(b.findall("joint")):
        b.remove(j)
    if translation_only:
        for ax, nm in (("1 0 0", "sx"), ("0 1 0", "sy"), ("0 0 1", "sz")):
            b.insert(0, ET.Element("joint", {"name": f"_{nm}", "type": "slide", "axis": ax}))
    else:
        b.insert(0, ET.Element("freejoint", {"name": "_free"}))
    for e in (ET.Element("geom", dict(
                  name="_floor", type="plane", size="2 2 0.1", contype="1",
                  conaffinity="1", solimp=LIBERO_SOLIMP, solref=LIBERO_SOLREF,
                  friction="0.95 0.3 0.1")),
              ET.Element("light", dict(pos="0 0 2", dir="0 0 -1", diffuse="0.8 0.8 0.8")),
              ET.Element("camera", dict(name="probe", pos="0.45 -0.45 0.35",
                                        xyaxes="0.7 0.7 0 -0.35 0.35 0.87"))):
        wb.insert(0, e)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, os.path.basename(obj_xml))
    tree.write(p)
    return p, b.get("name")


def _geom_mesh_world(model, data, gid):
    """One compiled geom as a trimesh in WORLD coordinates."""
    import mujoco
    import trimesh
    t = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], float)
    R = np.asarray(data.geom_xmat[gid], float).reshape(3, 3)
    size = np.asarray(model.geom_size[gid], float)
    if t == int(mujoco.mjtGeom.mjGEOM_BOX):
        m = trimesh.creation.box(extents=2.0 * size[:3])
    elif t == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        va = int(model.mesh_vertadr[mid]); vn = int(model.mesh_vertnum[mid])
        fa = int(model.mesh_faceadr[mid]); fn = int(model.mesh_facenum[mid])
        v = np.asarray(model.mesh_vert[va:va + vn], float)
        f = np.asarray(model.mesh_face[fa:fa + fn], int)
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    elif t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        m = trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1]))
    elif t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        m = trimesh.creation.icosphere(subdivisions=3, radius=float(size[0]))
    else:
        return None
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = pos
    m.apply_transform(T)
    return m


def split_geoms(model, data):
    """(collision parts, visual meshes) in world coordinates, from the COMPILED model."""
    import mujoco
    import trimesh
    col, vis = [], []
    for gid in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) == "_floor":
            continue
        m = _geom_mesh_world(model, data, gid)
        if m is None:
            continue
        collidable = bool(int(model.geom_contype[gid]) or int(model.geom_conaffinity[gid]))
        (col if collidable else vis).append(m)
    visual = trimesh.util.concatenate(tuple(vis)) if vis else None
    return col, visual


def subtree_mass_properties(model, data, root_bid: int):
    """Total mass and principal inertia of ``root_bid``'s complete subtree.

    LIBERO commonly puts the free joint on an otherwise massless wrapper body
    and all geoms on a nested body.  Reading ``model.body_mass[root_bid]`` then
    reports zero even though MuJoCo compiled a perfectly valid 54 g object.
    Aggregate each descendant's inertial frame and apply the parallel-axis
    theorem instead of confusing wrapper metadata with object mass.
    """
    members = []
    for bid in range(1, model.nbody):
        cur = bid
        while cur != 0 and cur != root_bid:
            cur = int(model.body_parentid[cur])
        if cur == root_bid:
            members.append(bid)
    masses = np.asarray([model.body_mass[i] for i in members], dtype=float)
    total = float(masses.sum())
    if not np.isfinite(total) or total <= 0:
        return total, [0.0, 0.0, 0.0]
    coms = np.asarray([data.xipos[i] for i in members], dtype=float)
    com = (masses[:, None] * coms).sum(axis=0) / total
    inertia = np.zeros((3, 3), dtype=float)
    for bid, mass, pos in zip(members, masses, coms):
        R = np.asarray(data.ximat[bid], dtype=float).reshape(3, 3)
        inertia += R @ np.diag(np.asarray(model.body_inertia[bid], float)) @ R.T
        delta = pos - com
        inertia += mass * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
    return total, np.linalg.eigvalsh(inertia).tolist()


def run_one(obj_xml: str, work: str, *, measure_fidelity: bool = False) -> dict:
    import mujoco
    import trimesh
    import coacd_solid_metrics as CSM

    name = os.path.splitext(os.path.basename(obj_xml))[0]
    wpath, body = build_world(obj_xml, os.path.join(work, "world"))
    model = mujoco.MjModel.from_xml_path(wpath)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    parts, visual = split_geoms(model, data)
    if visual is None or not parts:
        return {"name": name, "error": f"parts={len(parts)} visual={visual is not None}"}

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    mass, inertia = subtree_mass_properties(model, data, bid)
    fric = None
    for gid in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) == "_floor":
            continue
        if int(model.geom_contype[gid]) or int(model.geom_conaffinity[gid]):
            fric = tuple(float(x) for x in model.geom_friction[gid]); break

    ext = np.asarray(visual.extents, float)
    vol = float(abs(visual.volume)) if visual.is_watertight else float(abs(visual.convex_hull.volume))

    settle = AG.simulate_settle(model, body)
    offset = AG.measure_collision_visual_offset(model)
    zmin = float(visual.bounds[0][2]) - float(data.xpos[bid][2])

    def builder(theta):
        w, b = build_world(obj_xml, os.path.join(work, "incl"),
                           z0=-zmin + 1e-4, theta=theta, translation_only=True)
        return mujoco.MjModel.from_xml_path(w), b

    slide_lo, slide_hi = AG.measure_incline_slide(builder, fric[0])

    solid, solid_err = None, None
    if measure_fidelity:
        try:
            solid = CSM.measure_solid_coverage(
                visual, parts, surface_samples=8000, vertex_samples=4000, seed=0)
        except ValueError as e:
            solid_err = str(e)

    gates = {}
    gates["watertight"] = AG.check_watertight_meshes(parts, visual) \
        if hasattr(AG, "check_watertight_meshes") else _watertight_from_meshes(parts, visual)
    gates["scale"] = AG.check_scale(ext)
    # LIBERO IS the reference frame: source and compiled are the same object here,
    # so the frame gate degenerates to "did anything move", which is the honest
    # thing for a baseline -- it cannot be off from itself.
    signed_volume = _signed_volume_if_closed(visual)
    gates["frame"] = AG.check_frame(
        _LIBERO_UNITS, ext, ext,
        source_signed_volume=signed_volume,
        source_circumradius=AG.invariant_scale(visual.vertices),
        compiled_circumradius=AG.invariant_scale(visual.vertices))
    if measure_fidelity:
        if solid:
            gates["coacd"] = AG.check_coacd(
                solid["symmetric_normalized"], len(parts), True,
                under_coverage=solid["under_coverage_normalized"],
                over_coverage=solid["over_coverage_normalized"],
                measurement="solid_over_under_coverage_v1/calibration_candidate")
        else:
            gates["coacd"] = GateResult(
                gate="coacd", passed=False,
                measured={"measurement": "REFUSED", "part_count": len(parts)},
                threshold=frozen_gate_threshold(
                    {"containment_floor": CSM.MIN_CONTAINMENT_AGREEMENT}),
                detail="fidelity could not be measured: " + (solid_err or "")[:120])
    gates["collision"] = AG.check_collision(
        model, contacts_seen=settle["contacts_seen"],
        max_penetration=settle["max_penetration"], collision_visual_offset=offset)
    gates["mass"] = AG.check_mass(mass, mass, inertia, vol)
    gates["friction"] = AG.check_friction(fric, "libero_convention",
                                          slide_below=slide_lo, slide_above=slide_hi)
    return {"name": name, "source_xml": os.path.abspath(obj_xml),
            "mode": "coacd_calibration" if measure_fidelity else "native",
            "n_parts": len(parts), "mass": mass,
            "extents": ext.tolist(), "solid": solid, "solid_err": solid_err,
            "not_applicable": (([] if measure_fidelity else ["coacd"]) +
                               ([] if signed_volume is not None else
                                ["frame.signed_volume_nonwatertight"])),
            "gates": {k: {"passed": v.passed, "detail": v.detail[:200]}
                      for k, v in gates.items()}}


def _watertight_from_meshes(parts, visual):
    """The watertight gate takes paths; the baseline's parts are in memory."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ps = []
        for i, m in enumerate(parts):
            p = os.path.join(d, f"p{i:04d}.obj"); m.export(p); ps.append(p)
        vp = os.path.join(d, "vis.obj"); visual.export(vp)
        return AG.check_watertight(ps, vp)


from ingest_contracts import GateResult, UnitsFrame, frozen_gate_threshold  # noqa: E402
_LIBERO_UNITS = UnitsFrame(source_length_unit="m", source_up_axis="z",
                           source_handedness="right", scale_to_meters=1.0,
                           axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
                           origin_convention="mesh_origin")


ALL_GATES = ("watertight", "scale", "frame", "coacd",
             "collision", "mass", "friction", "render")


def classify_record(rec: dict, required=ALL_GATES) -> str:
    """三态判定：ALL_PASS / PARTIAL / FAIL（或 ERROR）。

    汇总原来写的是 `all(v["passed"] for v in rec["gates"].values())` —— 对**缺项**的
    dict 恒为真，于是「36/36 全过」掩盖了 `coacd` 与 `render` 根本没跑这件事。而被
    跳过的 `coacd` 恰是唯一没有在 LIBERO 上标定的一项（阈值来自 docs/06），所以那次
    step 2 没有回答它存在的意义所要回答的问题。

    正确写法一直在 `ingest_contracts.py:532`：先比对集合完整性，再看是否通过。
    「跑过的都过了」与「该跑的都跑了且都过了」是两个不同的断言，合并它们会把缺席
    读成肯定 —— 这是本仓库的第九次同形失效。
    """
    if "error" in rec:
        return "ERROR"
    gates = rec.get("gates", {})
    if any(not v.get("passed", False) for v in gates.values()):
        return "FAIL"
    if set(gates) != set(required):
        return "PARTIAL"
    return "ALL_PASS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libero-assets", default="")
    ap.add_argument("--xmls", nargs="*", default=[],
                    help="exact candidate XMLs; bypasses asset-directory discovery")
    ap.add_argument("--all-xml-files", action="store_true",
                    help="audit every XML file, including snippets and unregistered helpers")
    ap.add_argument("--measure-fidelity", action="store_true",
                    help="apply the CoACD gate; use only for its calibration candidates")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if not a.xmls and not a.libero_assets:
        ap.error("provide --libero-assets for native replay or --xmls for candidates")
    if a.measure_fidelity and not a.xmls:
        ap.error("--measure-fidelity requires explicit --xmls calibration candidates")

    discovered = []
    population = "explicit"
    xmls = [os.path.abspath(x) for x in a.xmls]
    if not xmls and a.all_xml_files:
        population = "all_xml_files"
        for g in OBJ_GROUPS:
            xmls += sorted(glob.glob(os.path.join(a.libero_assets, g, "*", "*.xml")))
    elif not xmls:
        population = "registered"
        discovered = discover_registered_xmls(a.libero_assets)
        xmls = [r["source_xml"] for r in discovered]
    if a.limit:
        xmls = xmls[:a.limit]
    mode = "coacd_calibration" if a.measure_fidelity else "native"
    suite = AG.gate_suite_manifest()
    suite_identity = {
        "version": suite["version"],
        "semantic_sha256": suite["actual_semantic_sha256"],
    }
    print(f"LIBERO 物体 MJCF {len(xmls)} 个 mode={mode} population={population}", flush=True)
    rows = []
    for i, x in enumerate(xmls, 1):
        print(f"  [START {i}/{len(xmls)}] {os.path.basename(x)}", flush=True)
        registration = next((d for d in discovered if d["source_xml"] == x), {})
        if not os.path.isfile(x):
            r = {"name": os.path.splitext(os.path.basename(x))[0],
                 "source_xml": x, "population": population,
                 "error": "FileNotFoundError: registered canonical XML is absent"}
        else:
            try:
                r = run_one(x, a.work, measure_fidelity=a.measure_fidelity)
            except Exception as exc:                                # noqa: BLE001
                r = {"name": os.path.splitext(os.path.basename(x))[0],
                     "source_xml": x,
                     "error": f"{type(exc).__name__}: {exc}"}
            r["population"] = population
        r["gate_suite"] = suite_identity
        r.update({k: v for k, v in registration.items()
                  if k not in {"source_xml", "exists"}})
        rows.append(r)
        if "error" in r:
            print(f"  !! {r['name']}: {r['error'][:110]}", flush=True)
        else:
            bad = [k for k, v in r["gates"].items() if not v["passed"]]
            print(f"  {r['name'][:44]:<44} parts={r['n_parts']:<4} "
                  f"{'ALL PASS' if not bad else 'FAIL ' + ' '.join(bad)}", flush=True)
        json.dump(rows, open(a.out, "w"), indent=1, default=str)
    ok = [r for r in rows if classify_record(r, ALL_GATES) == "ALL_PASS"]
    part = [r for r in rows if classify_record(r, ALL_GATES) == "PARTIAL"]
    bad = [r for r in rows if classify_record(r, ALL_GATES) == "FAIL"]
    err = [r for r in rows if "error" in r]
    n_eval = len(rows) - len(err)
    print(f"\n基线自检: 八项全跑且全过 {len(ok)}/{n_eval}；"
          f"部分（有 gate 未跑）{len(part)}；失败 {len(bad)}；异常 {len(err)}")
    if part:
        from collections import Counter as _C
        miss = _C()
        for r in part:
            for g in ALL_GATES:
                if g not in r.get("gates", {}):
                    miss[g] += 1
        print(f"  未跑的 gate: {dict(miss)}")
        print("  ⚠️ 「部分」不是「通过」—— 没跑的 gate 没有给出任何判定。")
    from collections import Counter
    c = Counter()
    for r in rows:
        if "error" in r: continue
        for k, v in r["gates"].items():
            if not v["passed"]: c[k] += 1
    print("  失败分布:", dict(c))
    return 1 if err or len(ok) != len(rows) else 0


if __name__ == "__main__":
    sys.exit(main())
