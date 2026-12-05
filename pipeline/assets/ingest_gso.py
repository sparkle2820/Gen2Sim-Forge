#!/usr/bin/env python3
"""Ingest Google Scanned Objects, with the P1 dedup rule actually enforced.

## Why GSO

`docs/14 §4` ranks it #2 on the coverage/lineage axes: 1030 real scans (not
generated), bare OBJ -- the cheapest possible input for this pipeline, which
already ends in CoACD -> MJCF -> gates. Measured 2026-08-20: the Fuel API is
reachable and every one of the 1033 catalogue entries carries
"Creative Commons Attribution 4.0 International". PartNet-Mobility still ranks
above it on coverage but is still unreachable.

## What this run is really testing

The dedup model (`variant_key` / `overlay_key` / `accept_if_new`) was built
against a handful of constructed examples. 1033 real scans of household objects,
against a library that already holds YCB household objects, is the first time it
meets a real distribution -- and the overlap is the point, not a side effect.

⚠ **Two dedup questions, two different tools, and they must not be conflated:**

    accept_if_new / geometry_hash   EXACT. Answers "is this the same FILE-level
                                    shape". `asset_registry`'s own docstring:
                                    any re-export mints a new key, so across two
                                    independently-scanned sources this is
                                    expected to fire almost never. A 0% hash hit
                                    rate is NOT evidence of no overlap.
    geometry_distance/classify_match TOLERANT, three-way. This is the one that
                                    answers "do we already own this shape", and
                                    the one whose number means something across
                                    sources.

Reporting only the first would be the exact mistake `docs/14 §5` warns about.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import asset_gates as AG
import asset_registry as AR
import ingest_ycb as IY
from ingest_contracts import (
    CollisionProvenance, GateResult, IngestedAsset, LiberoInterfaceBinding,
    PhysicsProvenance, RenderAvailability, SourceIngestManifest, SourceRef,
    REQUIRED_CPU_GATES, UnitsFrame, frozen_gate_threshold, passed_gate_set,
    sha256_file,
)

# GSO ships OBJ in METRES, Z up, from the Fuel SDF convention. Both are verified
# per asset by the scale and frame gates rather than trusted from this comment.
GSO_UNITS = UnitsFrame(
    source_length_unit="m", source_up_axis="z", source_handedness="right",
    scale_to_meters=1.0, axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
    origin_convention="mesh_origin")

GSO_LICENSE = "CC-BY-4.0"
GSO_URL = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"


def extract(zip_path: Path, dest: Path) -> tuple[Path, Path | None]:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    objs = sorted(glob.glob(str(dest / "**" / "model.obj"), recursive=True))
    if len(objs) != 1:
        raise ValueError(f"{zip_path.name}: expected one model.obj, found {len(objs)}")
    tex = sorted(glob.glob(str(dest / "**" / "texture.png"), recursive=True))
    return Path(objs[0]), (Path(tex[0]) if tex else None)


def dedup_verdict(reg: AR.AssetRegistry, gh: str, descriptor, n_vertices: int) -> dict:
    """Both questions, answered separately and labelled."""
    exact_hit = gh in reg.entries
    tolerant = reg.find_similar(descriptor, n_vertices=n_vertices)
    out = {"exact_hash_hit": bool(exact_hit), "tolerant": None}
    if tolerant:
        other_gh, entry, verdict = tolerant
        out["tolerant"] = {
            "verdict": verdict, "matched_geometry_hash": other_gh,
            "matched_name": entry.get("name"), "matched_source": entry.get("source"),
            "distance": float(np.abs(np.asarray(entry["descriptor"]) -
                                     np.asarray(descriptor)).max()),
            "tolerance": AR.match_tolerance(min(n_vertices,
                                                int(entry.get("n_vertices") or n_vertices))),
        }
    return out


def ingest_one(zip_path: Path, work: Path, reg: AR.AssetRegistry,
               identity_ledger: AR.IdentityLedger,
               archive_sha: str, sample: str):
    import mujoco
    from coacd_surface_metrics import measure_surface_hausdorff
    import coacd_solid_metrics as CSM

    gid = zip_path.stem
    name = f"gso_{gid}"[:96]
    print(f"\n=== {name}  [{sample}]", flush=True)

    obj, tex = extract(zip_path, work / "extracted" / gid)
    facts = IY.mesh_facts(obj)
    print(f"  mesh: {facts['n_vertices']} verts / {facts['n_faces']} faces  "
          f"watertight={facts['watertight']} uv={facts['has_uv']} "
          f"extents={np.round(facts['extents'], 4).tolist()}", flush=True)

    gh = AR.geometry_hash(str(obj))
    verts = AR._load_vertices(str(obj))
    desc = AR.geometry_descriptor(verts)
    dd = dedup_verdict(reg, gh, desc, facts["n_vertices"])
    tv = (dd["tolerant"] or {}).get("verdict")
    print(f"  dedup: exact_hash_hit={dd['exact_hash_hit']}  tolerant="
          f"{tv or 'NEW'}"
          + (f" vs {dd['tolerant']['matched_name']} "
             f"(d={dd['tolerant']['distance']:.4f} tol={dd['tolerant']['tolerance']:.4f})"
             if dd["tolerant"] else ""), flush=True)

    # P1 rule: 只接收几何 hash 未命中的。A SAME verdict from the tolerant matcher
    # is also a hit -- it is the verdict that can actually see across sources.
    if dd["exact_hash_hit"] or tv == "SAME":
        print("  -> 已拥有该几何，按 P1 规则跳过（不重复接收）", flush=True)
        return None, dd

    vis_sha = sha256_file(str(obj))
    coacd_root = work / "coacd" / gid
    if not coacd_root.exists():
        IY._run([sys.executable, os.path.join(HERE, "coacd_asset_pipeline.py"),
                 "--input", str(obj), "--output-root", str(coacd_root)] + IY.COACD_ARGS)
    index = json.loads((coacd_root / "index.json").read_text())
    rec = index["assets"][0]
    parts = sorted((coacd_root / "assets" / rec["asset"]).glob("part_*.obj"))
    params_sha = hashlib.sha256(
        json.dumps(rec["parameters"], sort_keys=True).encode()).hexdigest()

    haus = measure_surface_hausdorff(obj, coacd_root, scale=(1.0, 1.0, 1.0))
    nh_old = float(haus["sampled_symmetric_hausdorff_normalized"])
    solid, solid_err = None, None
    try:
        solid = CSM.measure_solid_coverage(obj, parts, surface_samples=8000,
                                           vertex_samples=4000, seed=0)
        nh = float(solid["symmetric_normalized"])
    except ValueError as exc:
        solid_err, nh = str(exc), float("nan")
    print(f"  coacd: {len(parts)} parts  OLD {nh_old:.5f}  SOLID "
          + (f"under {solid['under_coverage_normalized']:.5f} "
             f"over {solid['over_coverage_normalized']:.5f} sym {nh:.5f}"
             if solid else f"REFUSED ({solid_err[:60]})"), flush=True)

    mjcf = IY.build_mjcf(name, work / "mjcf" / gid, obj, parts, facts, tex)
    world = IY.world_wrap(mjcf, work / "mjcf" / gid / f"{name}_world.xml",
                          z0=float(-facts["bounds"][0][2]) + 0.02)
    model = mujoco.MjModel.from_xml_path(str(world))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    mass = float(model.body_mass[bid])
    inertia = [float(x) for x in model.body_inertia[bid]]
    gfric = None
    for g in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) == f"{name}_col000":
            gfric = tuple(float(x) for x in model.geom_friction[g])

    settle = AG.simulate_settle(model, name)
    offset = AG.measure_collision_visual_offset(model)
    rest_z = float(-facts["bounds"][0][2]) + 1e-4

    def builder(theta):
        w = IY.world_wrap(mjcf, work / "mjcf" / gid / f"{name}_incl.xml",
                          z0=rest_z, theta=theta, translation_only=True)
        return mujoco.MjModel.from_xml_path(str(w)), name

    slide_lo, slide_hi = AG.measure_incline_slide(builder, gfric[0])
    IY.world_wrap(mjcf, work / "mjcf" / gid / f"{name}_world.xml",
                  z0=float(-facts["bounds"][0][2]) + 0.02)

    gates = {}
    for key, fn in (
        ("watertight", lambda: AG.check_watertight([str(p) for p in parts], str(obj))),
        ("scale", lambda: AG.check_scale(facts["extents"])),
        ("frame", lambda: AG.check_frame(
            GSO_UNITS, facts["extents"], IY.compiled_mesh_extents(model, f"{name}_vis"),
            source_signed_volume=facts["signed_volume"],
            source_circumradius=AG.invariant_scale(verts),
            compiled_circumradius=AG.invariant_scale(
                IY.compiled_mesh_verts(model, f"{name}_vis")))),
        ("coacd", lambda: (
            AG.check_coacd(nh, len(parts), all(p["convex"] for p in rec["parts"]),
                           under_coverage=solid["under_coverage_normalized"],
                           over_coverage=solid["over_coverage_normalized"],
                           measurement="solid_over_under_coverage_v1")
            if solid else
            GateResult(gate="coacd", passed=False,
                       measured={"measurement": "REFUSED", "part_count": len(parts),
                                 "old_surface_hausdorff": nh_old},
                       threshold=frozen_gate_threshold(
                           {"containment_floor": CSM.MIN_CONTAINMENT_AGREEMENT}),
                       detail=("fidelity could not be measured: " + solid_err +
                               " -- 'not adjudicable', NOT 'the asset is bad'")))),
        ("collision", lambda: AG.check_collision(
            model, contacts_seen=settle["contacts_seen"],
            max_penetration=settle["max_penetration"],
            collision_visual_offset=offset)),
        ("mass", lambda: AG.check_mass(mass, mass, inertia, facts["volume_m3"])),
        ("friction", lambda: AG.check_friction(
            gfric, "libero_convention", slide_below=slide_lo, slide_above=slide_hi)),
    ):
        gates[key] = fn()
        print(f"  [{'PASS' if gates[key].passed else 'FAIL'}] {key:<11} "
              f"{gates[key].detail[:150]}", flush=True)

    asset = IngestedAsset(
        name=name, geometry_hash=gh, visual_mesh_sha256=vis_sha,
        source=SourceRef(
            source="gso", upstream_lineage=["Google Scanned Objects"],
            license_code=GSO_LICENSE, license_scope="assets", redistributable=True,
            upstream_url=GSO_URL + zip_path.name, archive_sha256=archive_sha,
            retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat()),
        units=GSO_UNITS,
        collision=CollisionProvenance(
            method="coacd", collision_hash=AR.collision_hash([str(p) for p in parts]),
            part_count=len(parts), derived_from=gh, params_sha256=params_sha),
        physics=PhysicsProvenance(
            mass_kg=mass, mass_source="density_assumed",
            density_kg_m3=IY.LIBERO_DENSITY, friction=gfric,
            friction_source="libero_convention", inertia_source="mujoco_compiled"),
        render=RenderAvailability(
            has_texture=tex is not None, has_uv=facts["has_uv"],
            cpu_render_ok=False, mjwarp_render_ok=False,
            texture_files=[tex.name] if tex else []),
        libero=LiberoInterfaceBinding(
            mjcf_path_rel=str(mjcf), mjcf_sha256=sha256_file(str(mjcf)),
            body_name=name,
            sites_present={s: True for s in
                           ("bottom_site", "top_site", "horizontal_radius_site")},
            joint_type="free", robosuite_object_class="MujocoXMLObject",
            visual_geom_group=1, collision_geom_group=0),
        gates=gates, n_vertices=facts["n_vertices"],
        extents_m=tuple(float(x) for x in facts["extents"]))

    # Identity admission is the authoritative seam.  Do it before mutating the
    # compatibility registry so a refused identity cannot leak into its saved
    # output when the caller catches the exception and continues the batch.
    AR.record_ingested_asset_identity(
        identity_ledger,
        record_prefix=f"gso:{gid}",
        source="gso",
        benchmark="Google Scanned Objects",
        upstream_lineage=["Google Scanned Objects"],
        geometry_hash=gh,
        collision_hash=asset.collision.collision_hash,
    )
    reg.add(gh, source="gso", upstream_lineage=["Google Scanned Objects"],
            license=GSO_LICENSE, derived_from=None, scale=1.0, name=name,
            n_vertices=facts["n_vertices"], descriptor=desc.tolist(),
            collision_hash=asset.collision.collision_hash,
            mjcf_sha256=asset.libero.mjcf_sha256, visual_mesh_sha256=vis_sha,
            upstream_archive_sha256=archive_sha)
    return asset, dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gso-root", required=True)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument(
        "--identity-ledger",
        help="unified identity ledger (default: REGISTRY.identity.json)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    work = Path(a.work).expanduser().resolve(); work.mkdir(parents=True, exist_ok=True)
    reg = AR.AssetRegistry(a.registry)
    identity_path = AR.identity_ledger_path(a.registry, a.identity_ledger)
    identity_ledger = AR.IdentityLedger(identity_path)
    print(f"registry starts with {len(reg.entries)} assets "
          f"({sum(1 for e in reg.entries.values() if 'descriptor' in e)} carry a descriptor)")
    sel = json.load(open(a.selection))
    man = SourceIngestManifest(source="gso")
    dedups, failures, skipped = {}, [], []

    for sample in ("sample_a", "sample_b"):
        names = sel[sample]
        if a.limit:
            names = names[:a.limit]
        for n in names:
            z = Path(a.gso_root) / f"{n}.zip"
            if not z.is_file():
                failures.append((n, "zip missing")); continue
            try:
                sha = sha256_file(str(z))
                asset, dd = ingest_one(
                    z, work, reg, identity_ledger, sha, sample)
                dd["sample"] = sample
                dedups[n] = dd
                if asset is None:
                    skipped.append(n)
                else:
                    man.assets[asset.name] = asset
            except Exception as exc:                                # noqa: BLE001
                print(f"  !! {n}: {type(exc).__name__}: {exc}", flush=True)
                failures.append((n, f"{type(exc).__name__}: {exc}"))
    reg.save()
    print(f"identity ledger: {identity_path}")
    man.notes = json.dumps({"failures": failures, "skipped_as_duplicate": skipped,
                            "dedup": dedups}, ensure_ascii=False)
    man.to_json(a.out)

    def tally(s):
        rows = [v for v in dedups.values() if v["sample"] == s]
        ex = sum(1 for v in rows if v["exact_hash_hit"])
        tol = {}
        for v in rows:
            k = (v["tolerant"] or {}).get("verdict") or "NEW"
            tol[k] = tol.get(k, 0) + 1
        return len(rows), ex, tol

    print("\n" + "=" * 70)
    for s, label in (("sample_a", "SAMPLE A（分层随机，可用于估计重叠率）"),
                     ("sample_b", "SAMPLE B（按名字定向，仅验机制，不可当作率）")):
        n, ex, tol = tally(s)
        print(f"{label}\n  n={n}  精确 hash 命中={ex}  容差判决={tol}")
    ok = [k for k, v in man.assets.items()
          if passed_gate_set(v.gates, REQUIRED_CPU_GATES)]
    print(f"\n接入 {len(man.assets)}；按 P1 规则跳过（已拥有）{len(skipped)}；失败 {len(failures)}")
    print(f"过全部 7 项 CPU 门禁：{len(ok)}/{len(man.assets)}")
    for name, asset in sorted(man.assets.items()):
        bad = ([f"MISSING:{g}" for g in REQUIRED_CPU_GATES if g not in asset.gates]
               + [g for g, r in asset.gates.items() if not r.passed])
        print(f"  {name:<52} {'ALL PASS' if not bad else 'FAIL ' + str(bad)}")


if __name__ == "__main__":
    main()
