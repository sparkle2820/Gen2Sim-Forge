"""Reliability of the TRELLIS.2 -> sim path: all three seeds through the SAME S2.

W5 generated three seeds (42/43/44) and compared them at the raw-mesh level, then
physicalised and shipped exactly one of them.  The registration round's own numbers
say seed 43 was the BEST of the three (ICP cost 4.2e-06 against 4.2e-05 and 1.5e-05;
mean surface deviation 0.66 mm against 1.40 and 1.01), so every downstream number
this line has quoted for a "generated asset" is a number for the best seed, not a
typical one.  This script removes that selection effect: the other two seeds go
through the identical S2 pipeline, and the benchmark arm is re-run alongside them so
the process is held fixed and only the asset varies.

The S2 code below is copied verbatim from `w5_physicalize.py` (the shell-fill trap
and its volume assertion included) rather than imported, because the point is that
seeds 42 and 44 meet the same process seed 43 met, not a later revision of it.

Added on top of that round: the package-level gates that do not need an appearance
fit (watertight hulls, metric scale, CoACD coverage), and a re-registration of each
REPAIRED mesh to the repaired benchmark -- the earlier deviations were measured on
raw meshes, before the 1/256 voxel repair that the shipped asset actually carries.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

REPO = "/root/a07_testrepo"
sys.path.insert(0, REPO + "/pipeline/assets")

DECIMATE = os.environ.get("DECIMATE", "0") == "1"
SOLID = os.environ.get("SOLID", "0") == "1"   # see gates(): 32.6 GB and refuses anyway
OUT = Path(os.environ.get("OUT", "/root/w5c"))
GT_OBJ = Path("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
              "tomato_sauce/textured.obj")
GT_SCALE = 0.01                # from tomato_sauce.xml's mesh scale
DENSITY = 100.0                # LIBERO's own density for this object, kg/m^3
#: 256 is what the shipped G01 asset was repaired at.  It is also the pitch at which
#: two of the three seeds fail, so the run is repeated at a pitch where they survive.
VOXEL_DIV = int(os.environ.get("VOXEL_DIV", "256"))
DECIMATE_FACES = 60_000

#: metres per unit box, each from that seed's own ICP registration (register.json)
ARMS = [
    ("benchmark", GT_OBJ, GT_SCALE),
    ("seed42", Path("/root/w5_gen/tomato_sauce_seed42.glb"), 0.08956690707008841),
    ("seed43", Path("/root/w5_gen/tomato_sauce_seed43.glb"), 0.08757588429260091),
    ("seed44", Path("/root/w5_gen/tomato_sauce_seed44.glb"), 0.08923809080892507),
]

#: ARMS=<json> swaps in another generator's meshes.  The point of the env hook rather
#: than a second script is that a competing generator must meet the SAME S2 -- same
#: fill, same pitch, same CoACD call -- or the survival numbers are not comparable.
#: Format: [["tag", "/path/mesh.glb", metres_per_unit_box], ...]
if os.environ.get("ARMS"):
    ARMS = [(t, Path(p), float(s)) for t, p, s in json.loads(os.environ["ARMS"])]


def biggest(p: Path) -> trimesh.Trimesh:
    sc = trimesh.load(str(p), process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy()
    m.merge_vertices()
    return m


def watertight(m: trimesh.Trimesh, div: int) -> tuple[trimesh.Trimesh, dict]:
    """Voxelise, fill SOLID, re-surface.  Verbatim from w5_physicalize.py."""
    pitch = float(np.linalg.norm(m.bounds[1] - m.bounds[0])) / div
    surface = m.voxelized(pitch=pitch)
    vg = m.voxelized(pitch=pitch).fill(method="base")
    r = vg.marching_cubes
    r.apply_transform(vg.transform)
    bbox = float(np.prod(m.bounds[1] - m.bounds[0]))
    frac = float(abs(r.volume) / bbox) if bbox > 0 else 0.0
    info = {"pitch_m": pitch, "surface_voxels": int(surface.filled_count),
            "filled_voxels": int(vg.filled_count),
            "volume_fraction_of_bbox": frac}
    info["shell"] = bool(vg.filled_count <= surface.filled_count * 1.05 or frac < 0.15)
    info["watertight"] = bool(r.is_watertight)
    info["euler"] = int(r.euler_number)
    return r, info


def build(tag: str, mesh_path: Path, scale: float) -> tuple[dict, trimesh.Trimesh]:
    t0 = time.perf_counter()
    raw = biggest(mesh_path)
    rec = {"tag": tag, "source": str(mesh_path), "scale_m_per_unit": scale,
           "raw": {"vertices": int(len(raw.vertices)), "faces": int(len(raw.faces)),
                   "watertight": bool(raw.is_watertight),
                   "euler": int(raw.euler_number)}}
    raw.apply_scale(scale)
    rec["extents_mm"] = [float(v) * 1000 for v in (raw.bounds[1] - raw.bounds[0])]
    print("%-10s raw %7d faces wt=%-5s euler=%-6d  extents %s mm"
          % (tag, len(raw.faces), raw.is_watertight, raw.euler_number,
             [round(v, 1) for v in rec["extents_mm"]]), flush=True)

    wt, fill_info = watertight(raw, VOXEL_DIV)
    rec["repaired"] = {"vertices": int(len(wt.vertices)), "faces": int(len(wt.faces)),
                       "watertight": bool(wt.is_watertight),
                       "euler": int(wt.euler_number),
                       "volume_cm3": float(abs(wt.volume) * 1e6), **fill_info}
    print("%-10s repaired %7d faces wt=%-5s euler=%-6d volume %.2f cm^3 (%.0f%% of bbox)"
          % (tag, len(wt.faces), wt.is_watertight, wt.euler_number,
             rec["repaired"]["volume_cm3"],
             fill_info["volume_fraction_of_bbox"] * 100), flush=True)
    if fill_info["shell"] or not wt.is_watertight:
        # A seed that does not survive S2 at the shipped settings is the answer to
        # the reliability question, not a reason to stop.  Sweep the one knob the
        # repair has -- voxel pitch -- so the failure is characterised, not just noted.
        rec["s2_failed"] = {"step": "watertight_repair", "at_div": VOXEL_DIV,
                            "shell": fill_info["shell"],
                            "watertight": bool(wt.is_watertight),
                            "euler": int(wt.euler_number)}
        sweep = []
        for div in (64, 128, 192, 384):
            try:
                alt, alt_info = watertight(raw, div)
                sweep.append({"div": div, "faces": int(len(alt.faces)),
                              "watertight": alt_info["watertight"],
                              "euler": alt_info["euler"], "shell": alt_info["shell"],
                              "volume_cm3": float(abs(alt.volume) * 1e6),
                              "volume_fraction_of_bbox": alt_info["volume_fraction_of_bbox"]})
                print("  %-8s pitch 1/%-4d faces %7d wt=%-5s euler=%-7d vol %6.2f cm^3 (%.0f%%)"
                      % (tag, div, len(alt.faces), alt_info["watertight"],
                         alt_info["euler"], abs(alt.volume) * 1e6,
                         alt_info["volume_fraction_of_bbox"] * 100), flush=True)
            except Exception as exc:  # noqa: BLE001 - any failure is a data point
                sweep.append({"div": div, "error": "%s: %s" % (type(exc).__name__, exc)})
                print("  %-8s pitch 1/%-4d %s" % (tag, div, exc), flush=True)
        rec["s2_failed"]["pitch_sweep"] = sweep
        rec["total_s"] = round(time.perf_counter() - t0, 1)
        print("%-10s S2 FAILED at the watertight step (%.1fs)" % (tag, rec["total_s"]),
              flush=True)
        return rec, None

    # The shipped G01 run recorded `decimated.applied = False`: `fast_simplification`
    # was not installed then, the except branch fired, and CoACD got the full repaired
    # mesh.  It IS importable on this box now, so the same script silently takes the
    # other branch and hands CoACD a 60k-face mesh that is NOT watertight.  Holding the
    # process fixed to what actually shipped is the only way to read seed variance, so
    # decimation is off by default here; DECIMATE=1 runs the drifted path for comparison.
    dec, decimated = wt, False
    if DECIMATE and len(wt.faces) > DECIMATE_FACES:
        try:
            dec = wt.simplify_quadric_decimation(face_count=DECIMATE_FACES)
            decimated = True
        except (TypeError, ImportError, ModuleNotFoundError) as exc:
            print("%-10s decimation unavailable (%s); CoACD gets the full mesh"
                  % (tag, type(exc).__name__), flush=True)
    rec["decimate_requested"] = DECIMATE
    rec["decimated"] = {"faces": int(len(dec.faces)),
                        "watertight": bool(dec.is_watertight),
                        "applied": decimated}
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    visual = d / "canonical.obj"
    dec.export(visual)

    cmd = [sys.executable, REPO + "/pipeline/assets/coacd_asset_pipeline.py",
           "--input", str(visual), "--output-root", str(d / "coacd"),
           "--threshold", "0.02", "--real-metric", "--no-merge"]
    t = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-2000:], flush=True)
        raise SystemExit("%s: coacd pipeline failed" % tag)
    hulls = sorted(str(h) for h in (d / "coacd" / "assets").rglob("part_*.obj"))
    rec["coacd"] = {"seconds": round(time.perf_counter() - t, 1),
                    "hulls": len(hulls), "params": "threshold 0.02, real_metric, no_merge"}
    print("%-10s coacd %d hulls in %.1fs" % (tag, len(hulls), rec["coacd"]["seconds"]),
          flush=True)

    mass = float(abs(wt.volume) * DENSITY)
    inertia = wt.moment_inertia * (mass / abs(wt.volume) / 1.0)
    evals = np.linalg.eigvalsh(inertia)
    rec["inertial"] = {"com": [float(v) for v in wt.center_mass],
                       "mass_kg": mass,
                       "inertia_diag": [float(max(v, 1e-12)) for v in evals],
                       "density_kg_m3": DENSITY,
                       "source": "repaired watertight mesh at a fixed density"}
    rec["visual"] = str(visual)
    rec["hulls"] = hulls
    rec["total_s"] = round(time.perf_counter() - t0, 1)
    print("%-10s mass %.4f kg  total %.1fs\n" % (tag, mass, rec["total_s"]), flush=True)
    return rec, wt


def gates(rec: dict) -> dict:
    """The package gates that do not need an appearance fit."""
    import asset_gates as G

    out = {}
    r = G.check_watertight(rec["hulls"], rec["visual"])
    out["watertight"] = {"passed": r.passed, "detail": r.detail, "measured": r.measured}
    r = G.check_scale([v / 1000.0 for v in rec["extents_mm"]])
    out["scale"] = {"passed": r.passed, "detail": r.detail}
    # `measure_solid_coverage` is the gate's preferred measurement and it is NOT
    # usable here, for two separate reasons, both measured by `probe_gates.py` on
    # the arms this script had already built:
    #   * it REFUSES on the benchmark arm -- `assert_containment_reliable` finds the
    #     winding-number inside-test agrees with known answers only 0.784 of the time
    #     (floor 0.9; outward 0.885, inward 0.683).  The voxel-repaired meshes come
    #     back `is_watertight=True` but carry dozens of through-tunnels (benchmark
    #     euler -112), and no inside-test survives that;
    #   * it costs 32.6 GB peak RSS on the benchmark's 410k-face mesh and was
    #     OOM-killed outright on seed43 -- which is what silently killed the first
    #     four-arm run at exactly this step.
    # So the number here is the surface Hausdorff, which is a valid stand-in ONLY
    # because every arm comes back with a single hull (its exterior filter is
    # defective for multi-part decompositions).  The measurement name travels with
    # the number, which is what `GateResult.measured` exists for.
    solid = {"attempted": SOLID,
             "why_skipped": None if SOLID else
             "refuses on the benchmark arm (containment reliability 0.784 < 0.9) and "
             "peaks 32.6 GB / OOM-kills on these meshes; see probe_gates.py"}
    if SOLID:
        from coacd_solid_metrics import measure_solid_coverage
        cov = measure_solid_coverage(rec["visual"], rec["hulls"], seed=0)
        worst, kind = max(cov["under_coverage"], cov["over_coverage"]), "solid_coverage"
        extra = {"solid": {**solid, **cov}}
    else:
        from coacd_surface_metrics import measure_surface_hausdorff
        # artifact_root is the CoACD output root (the dir holding index.json),
        # not the per-asset folder: .../coacd/assets/<asset>/part_000.obj -> .../coacd
        h = measure_surface_hausdorff(Path(rec["visual"]),
                                      Path(rec["hulls"][0]).parents[2],
                                      scale=(1.0, 1.0, 1.0), seed=0)
        worst = float(h["sampled_symmetric_hausdorff_normalized"])
        kind = "surface_hausdorff"
        extra = {"solid": solid,
                 "sampled_symmetric_hausdorff_mm": h["sampled_symmetric_hausdorff_mm"],
                 "sampled_symmetric_hausdorff_normalized": worst,
                 "coacd_part_count": h["coacd_part_count"]}
    r = G.check_coacd(worst, len(rec["hulls"]), True, measurement=kind)
    out["coacd"] = {"passed": r.passed, "detail": r.detail,
                    "measurement": kind, **extra}
    for k, v in out.items():
        print("  gate %-11s %s  %s" % (k, "PASS" if v["passed"] else "FAIL",
                                       str(v["detail"])[:110]), flush=True)
    return out


def deviation(gen: trimesh.Trimesh, gt: trimesh.Trimesh) -> dict:
    """Same method as w5_register.py, but on the REPAIRED meshes."""
    t0 = time.perf_counter()
    matrix, cost = trimesh.registration.mesh_other(gen, gt, samples=2000, scale=True,
                                                   icp_first=10, icp_final=50)
    g = gen.copy()
    g.apply_transform(matrix)
    from scipy.spatial import cKDTree
    d_gt2g = cKDTree(g.vertices).query(gt.vertices)[0] * 1000.0
    d_g2gt = cKDTree(gt.vertices).query(g.vertices)[0] * 1000.0
    def stats(d):
        return {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)),
                "p99": float(np.percentile(d, 99)), "max": float(d.max())}
    return {"align_s": round(time.perf_counter() - t0, 1), "icp_cost": float(cost),
            "recovered_scale": float(np.linalg.det(matrix[:3, :3]) ** (1 / 3)),
            "bench_to_gen_mm": stats(d_gt2g), "gen_to_bench_mm": stats(d_g2gt),
            "method": "trimesh.registration.mesh_other + nearest-vertex KD-tree, on the "
                      "1/256 voxel-REPAIRED meshes (w5_register.py measured raw ones)"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meshes = [], {}
    for tag, path, scale in ARMS:
        rec, wt = build(tag, path, scale)
        if wt is not None:
            rec["gates"] = gates(rec)
            meshes[tag] = wt
        rows.append(rec)
        # written after EVERY arm: the first run of this script was killed mid-gates
        # and lost three arms' worth of work that had already been computed
        (OUT / "physicalize.json").write_text(json.dumps(rows, indent=1))
    (OUT / "physicalize.json").write_text(json.dumps(rows, indent=1))

    print("\n===== repaired-mesh deviation to the repaired benchmark =====", flush=True)
    dev = {}
    for tag in ("seed42", "seed43", "seed44"):
        if tag not in meshes:
            print("%-8s skipped: S2 failed" % tag, flush=True)
            continue
        dev[tag] = deviation(meshes[tag], meshes["benchmark"])
        print("%-8s icp %.2e  bench->gen mean %.2f p99 %.2f mm | gen->bench mean %.2f "
              "p99 %.2f mm" % (tag, dev[tag]["icp_cost"],
                               dev[tag]["bench_to_gen_mm"]["mean"],
                               dev[tag]["bench_to_gen_mm"]["p99"],
                               dev[tag]["gen_to_bench_mm"]["mean"],
                               dev[tag]["gen_to_bench_mm"]["p99"]), flush=True)
    (OUT / "register_repaired.json").write_text(json.dumps(dev, indent=1))

    print("\n===== spread across seeds (benchmark for reference) =====", flush=True)
    print("%-10s %10s %10s %8s %7s %28s" %
          ("arm", "volume_cm3", "mass_kg", "hulls", "euler", "extents_mm"))
    for r in rows:
        if "s2_failed" in r:
            print("%-10s %10.2f %10s %8s %7d %28s   S2 FAILED (%s)" %
                  (r["tag"], r["repaired"]["volume_cm3"], "-", "-",
                   r["repaired"]["euler"], [round(v, 1) for v in r["extents_mm"]],
                   "shell" if r["s2_failed"]["shell"] else "not watertight"), flush=True)
            continue
        print("%-10s %10.2f %10.5f %8d %7d %28s" %
              (r["tag"], r["repaired"]["volume_cm3"], r["inertial"]["mass_kg"],
               r["coacd"]["hulls"], r["repaired"]["euler"],
               [round(v, 1) for v in r["extents_mm"]]), flush=True)
    gen = [r for r in rows if r["tag"] != "benchmark" and "s2_failed" not in r]
    print("S2 survival: %d of %d generated seeds" % (len(gen), len(rows) - 1))
    if not gen:
        return 0
    b = rows[0]
    v = np.array([r["repaired"]["volume_cm3"] for r in gen])
    print("\ngenerated volume: mean %.2f cm^3, spread %.2f cm^3 (%.1f%% of mean), "
          "benchmark %.2f (%.1f%% off)" %
          (v.mean(), v.max() - v.min(), 100 * (v.max() - v.min()) / v.mean(),
           b["repaired"]["volume_cm3"],
           100 * (v.mean() - b["repaired"]["volume_cm3"]) / b["repaired"]["volume_cm3"]))
    print("wrote %s and %s" % (OUT / "physicalize.json", OUT / "register_repaired.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
