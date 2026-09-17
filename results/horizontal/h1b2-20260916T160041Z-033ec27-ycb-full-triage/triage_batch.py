#!/usr/bin/env python3
"""H1b-2 batch triage: descriptors, fixed signature rules, stratified audit sampling."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh

REPO = Path("<lxc>/cwmj-horizontal")
H1C1 = REPO / "results/horizontal/h1c1-20260916T130518Z-28d5e5a-thin-wall-metrics"
H1C2 = REPO / "results/horizontal/h1c2-20260916T133438Z-6154469-distance-metric-fix"
for p in (str(H1C1), str(H1C2)):
    if p not in sys.path:
        sys.path.insert(0, p)
import thin_wall_metrics as TWM          # noqa: E402
import mjcf_surfaces as MS               # noqa: E402

GATES = ["watertight", "scale", "frame", "collision", "mass", "friction"]
PRIORITY = ["ERROR", "INCOMPLETE", "GATE_FAIL", "COACD_FAIL", "COACD_NA",
            "UNCLASSIFIED", "SANITY", "PASS_CLEAN"]
N_SAMPLE = 15
SEED = 20260916


def _load_notes(manifest):
    notes = manifest.get("notes", {})
    if isinstance(notes, str):
        try:
            notes = json.loads(notes)
        except Exception:
            notes = {}
    return notes if isinstance(notes, dict) else {}


def _visual_obj(work, oid):
    hits = sorted((Path(work) / "extracted" / oid).glob("**/textured.obj"))
    return hits[0] if hits else None


def _read_status(status_path):
    rows = {}
    with open(status_path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            oid, rc, elapsed = parts[0], parts[1], parts[2]
            try:
                rc_i, el_f = int(rc), float(elapsed)
            except ValueError:
                continue
            rows[oid] = {"rc": rc_i, "elapsed_s": el_f, "ingested": "\t".join(parts[3:])}
    return rows


def describe_one(args):
    oid, work, registry = args
    t0 = time.time()
    rec = {"id": oid, "triage_error": "", "manifest_present": False}
    # Manifest FIRST: the signature rules must not depend on mesh loading succeeding.
    gate_detail, ladder = {}, []
    try:
        mpath = Path(registry) / oid / "manifest.json"
        if mpath.exists():
            rec["manifest_present"] = True
            man = json.loads(mpath.read_text())
            notes = _load_notes(man)
            rec["notes_failures"] = notes.get("failures", [])
            asset = next(iter(man.get("assets", {}).values()), None)
            if asset:
                gates = asset.get("gates", {})
                gate_detail = {g: gates.get(g, {}).get("passed") for g in GATES}
                coacd = gates.get("coacd", {})
                rec["coacd_passed"] = coacd.get("passed")
                rec["coacd_measurement"] = (coacd.get("measured", {}) or {}).get("measurement")
                rec["coacd_detail"] = (coacd.get("detail") or "")[:300]
            for entries in (notes.get("coacd_ladder") or {}).values():
                ladder = entries or []
                break
    except Exception as exc:
        rec["manifest_error"] = f"{type(exc).__name__}: {exc}"
    rec["gate_passed"] = gate_detail
    rec["n_assets"] = 1 if gate_detail else 0
    rec["ladder"] = [{"threshold": e.get("threshold"), "status": e.get("status"),
                      "part_count": e.get("part_count")} for e in ladder]
    rec["ladder_attempts"] = len(ladder)
    chosen = None
    for e in ladder:
        if e.get("status") == "PASS":
            chosen = e
            break
    if chosen is None and ladder:
        chosen = ladder[-1]
    rec["chosen_threshold"] = (chosen or {}).get("threshold")
    rec["chosen_part_count"] = (chosen or {}).get("part_count")

    # Descriptors (each failure is recorded, never fatal).
    try:
        vis_path = _visual_obj(work, oid)
        if vis_path is None:
            raise FileNotFoundError(f"no textured.obj under {work}/extracted/{oid}")
        visual = trimesh.load(vis_path, force="mesh", process=True)
        ext = np.asarray(visual.extents, dtype=float)
        diag = float(np.linalg.norm(ext))
        rec["visual_obj"] = str(vis_path)
        rec["visual_bbox_mm"] = (ext * 1000).tolist()
        rec["diagonal_mm"] = diag * 1000
        rec["visual_watertight"] = bool(visual.is_watertight)
        rec["visual_boundary_edges"] = int(len(trimesh.grouping.group_rows(
            visual.edges_sorted, require_count=1)))
        # NOTE: mesh.split(only_watertight=False) routes through fill_holes() in this
        # trimesh build, which needs networkx (not installed). Count components directly.
        rec["visual_components"] = int(len(trimesh.graph.connected_components(
            visual.face_adjacency, nodes=np.arange(len(visual.faces)))))

        pts, fidx = trimesh.sample.sample_surface(visual, 2000, seed=0)
        normals = np.asarray(visual.face_normals, dtype=np.float64)[fidx]
        thickness, tstats = TWM.local_thickness(visual, pts, normals)
        finite = thickness[np.isfinite(thickness)]
        rec["thickness_median_mm"] = float(np.median(finite) * 1000) if finite.size else float("nan")
        rec["thickness_p10_mm"] = float(np.percentile(finite, 10) * 1000) if finite.size else float("nan")
        rec["thickness_nan_frac"] = float(tstats["nan_frac"])
        rec["thickness_over_diag"] = (rec["thickness_median_mm"] / rec["diagonal_mm"]
                                      if finite.size and diag > 0 else float("nan"))

        xml = Path(work) / "mjcf" / oid / f"ycb_{oid}.xml"
        if xml.exists():
            surf = MS.surfaces_from_mjcf(xml)
            # Distance is measured on the compiled MJCF visual surface (same basis as
            # H1c-2), while the descriptors above come from the raw extracted OBJ.
            d2 = MS.surface_distance_v2(surf["visual"], surf["parts"], n=20000, seed=0)
            rec.update({k: d2[k] for k in ("method", "failed_parts", "parts",
                                           "v2c_p50_mm", "v2c_p95_mm", "c2v_p50_mm",
                                           "c2v_p95_mm", "bilateral_p95_mm",
                                           "bilateral_p95_normalized",
                                           "visual_bbox_mm", "collision_bbox_mm")})
            vb = np.asarray(d2["visual_bbox_mm"], dtype=float)
            cb = np.asarray(d2["collision_bbox_mm"], dtype=float)
            rec["bbox_absdiff_mm"] = np.abs(cb - vb).tolist()
            rec["bbox_absdiff_max_mm"] = float(np.max(np.abs(cb - vb)))
            union, _, _ = MS.union_exterior(surf["parts"])
            if union is not None:
                upts, _ = trimesh.sample.sample_surface(union, 20000, seed=0)
                _, du, _ = trimesh.proximity.closest_point(surf["visual"], upts)
                lo, hi = surf["visual"].bounds
                inside = np.all((upts >= lo) & (upts <= hi), axis=1)
                far = du > 0.005
                rec["c2v_far_count"] = int(far.sum())
                rec["c2v_far_inside_bbox_frac"] = (float(inside[far].mean())
                                                   if far.any() else float("nan"))
        else:
            rec["triage_error"] = rec["triage_error"] or f"no mjcf at {xml}"
    except Exception as exc:
        rec["triage_error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-800:]
    rec["triage_seconds"] = round(time.time() - t0, 3)
    return rec


def signatures(rec):
    sigs = []
    rc = rec.get("rc")
    if rc is None or rc not in (0, 124):
        sigs.append(f"ERROR:exit_{rc}")
    if rec.get("notes_failures"):
        sigs.append("ERROR:gate_failures")
    if not rec.get("manifest_present", False):
        sigs.append("ERROR:manifest_missing")
    if rc == 124:
        sigs.append("INCOMPLETE:timeout")
    gates = rec.get("gate_passed") or {}
    for g in GATES:
        if gates.get(g) is False:
            sigs.append(f"GATE_FAIL:{g}")
    if rec.get("coacd_passed") is False:
        ladder = rec.get("ladder") or []
        na = (rec.get("coacd_measurement") == "REFUSED"
              or any(e.get("status") == "NOT_ADJUDICABLE" for e in ladder)
              or "not adjudicable" in (rec.get("coacd_detail") or "").lower())
        if na:
            med, diag = rec.get("thickness_median_mm"), rec.get("diagonal_mm")
            if med is None or diag in (None, 0) or not math.isfinite(med) or med < 0.01 * diag:
                sigs.append("COACD_NA:thin_wall")
            else:
                sigs.append("COACD_NA:other")
        else:
            sigs.append("COACD_FAIL:ladder_exhausted")
    if rec.get("chosen_part_count") == 42:
        sigs.append("SANITY:part_cap_hit")
    if (rec.get("bbox_absdiff_max_mm") or 0.0) > 3.0:
        sigs.append("SANITY:bbox_inflation_abs")
    c2v = rec.get("c2v_p95_mm")
    frac = rec.get("c2v_far_inside_bbox_frac")
    if c2v is not None and c2v > 5.0 and frac is not None and math.isfinite(frac) and frac >= 0.5:
        sigs.append("SANITY:c2v_interior")
    # UNCLASSIFIED only when no other rule fires (card: "无法套用上面的规则").
    if rec.get("triage_error") and not sigs:
        sigs.append("UNCLASSIFIED")
    if not sigs:
        sigs.append("PASS_CLEAN")
    return sigs


def main_signature(sigs):
    for p in PRIORITY:
        for s in sigs:
            if s == p or s.startswith(p + ":"):
                return s
    return sigs[0]


def audit_sample(admitted, recs):
    meta = {"n_target": N_SAMPLE, "seed": SEED, "pool_size": len(admitted)}
    picked = {}
    if not admitted:
        meta["mode"] = "empty"
        return [], meta
    rows = sorted(admitted, key=lambda i: (recs[i].get("diagonal_mm") or 0.0, i))
    diags = [recs[i].get("diagonal_mm") or 0.0 for i in rows]
    meta["diagonal_min_mm"] = min(diags)
    meta["diagonal_max_mm"] = max(diags)
    if len(rows) <= 19:
        meta["mode"] = "all"
        for i in rows:
            picked[i] = "random:all"
    else:
        meta["mode"] = "stratified"
        q1 = float(np.percentile(diags, 100.0 / 3.0))
        q2 = float(np.percentile(diags, 200.0 / 3.0))
        d = {i: (recs[i].get("diagonal_mm") or 0.0) for i in rows}
        layers = {"small": [i for i in rows if d[i] <= q1],
                  "medium": [i for i in rows if q1 < d[i] <= q2],
                  "large": [i for i in rows if d[i] > q2]}
        meta["layer_boundaries_mm"] = {"q1": q1, "q2": q2}
        meta["layer_sizes"] = {k: len(v) for k, v in layers.items()}
        alloc = {k: max(1, int(round(N_SAMPLE * len(v) / len(rows)))) for k, v in layers.items()}
        while sum(alloc.values()) > N_SAMPLE:
            k = max(alloc, key=lambda k: (alloc[k], len(layers[k])))
            alloc[k] -= 1
        while sum(alloc.values()) < N_SAMPLE:
            k = max(alloc, key=lambda k: (len(layers[k]), -alloc[k]))
            alloc[k] += 1
        meta["layer_alloc"] = alloc
        rng = np.random.default_rng(SEED)
        for k, members in layers.items():
            members = sorted(members)
            take = min(alloc[k], len(members))
            for i in rng.choice(len(members), size=take, replace=False):
                picked[members[int(i)]] = f"random:{k}"
        meta["layer_ids"] = {k: sorted(v) for k, v in layers.items()}

    def _finite(x):
        return x is not None and isinstance(x, (int, float)) and math.isfinite(x)

    risks = [
        ("slowest_low_threshold", lambda i: (
            -((recs[i].get("chosen_threshold") is not None
               and recs[i].get("chosen_threshold") < 0.05)),
            -(recs[i].get("elapsed_s") or 0.0))),
        ("max_bbox_absdiff", lambda i: (-(recs[i].get("bbox_absdiff_max_mm") or 0.0),)),
        ("max_bilateral_p95", lambda i: (-(recs[i].get("bilateral_p95_mm") or 0.0),)),
        ("min_thickness_over_diag", lambda i: (
            recs[i].get("thickness_over_diag") if _finite(recs[i].get("thickness_over_diag"))
            else float("inf"),)),
    ]
    for name, key in risks:
        pool = [i for i in rows if i not in picked] or rows
        if not pool:
            continue
        best = min(pool, key=lambda i: (key(i), i))
        picked[best] = f"risk:{name}"
    return ([{"id": i, "reason": r} for i, r in sorted(picked.items(),
                                                       key=lambda kv: (kv[1], kv[0]))], meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--parallelism", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = _read_status(args.status)
    ids = sorted(status)
    t0 = time.time()
    payload = [(i, args.work, args.registry) for i in ids]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        descs = list(ex.map(describe_one, payload))
    by_id = {d["id"]: d for d in descs}
    jobs = []
    for i in ids:
        j = {"id": i, "rc": status[i]["rc"], "elapsed_s": status[i]["elapsed_s"],
             "ingested": status[i]["ingested"]}
        j.update(by_id.get(i, {"triage_error": "no descriptor"}))
        j["signatures"] = signatures(j)
        j["main_signature"] = main_signature(j["signatures"])
        j["channel"] = ("ADMITTED_STANDARD" if j["main_signature"] == "PASS_CLEAN"
                        else "QUARANTINE")
        jobs.append(j)

    classes = {}
    for j in jobs:
        classes.setdefault(j["main_signature"], []).append(j["id"])
    admitted = sorted(j["id"] for j in jobs if j["channel"] == "ADMITTED_STANDARD")
    recs = {j["id"]: j for j in jobs}
    sample, sample_meta = audit_sample(admitted, recs)
    for s in sample:
        j = recs.get(s["id"], {})
        s.update({"diagonal_mm": j.get("diagonal_mm"),
                  "chosen_threshold": j.get("chosen_threshold"),
                  "chosen_part_count": j.get("chosen_part_count"),
                  "bilateral_p95_mm": j.get("bilateral_p95_mm"),
                  "thickness_median_mm": j.get("thickness_median_mm"),
                  "bbox_absdiff_max_mm": j.get("bbox_absdiff_max_mm"),
                  "elapsed_s": j.get("elapsed_s")})

    keys = sorted({k for j in jobs for k in j})
    with (out / "triage.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for j in jobs:
            row = {}
            for k in keys:
                v = j.get(k, "")
                row[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
            w.writerow(row)
    (out / "classes.json").write_text(json.dumps(classes, indent=2, ensure_ascii=False))
    with (out / "audit_sample.csv").open("w", newline="") as fh:
        fields = ["id", "reason", "diagonal_mm", "chosen_threshold", "chosen_part_count",
                  "bilateral_p95_mm", "thickness_median_mm", "bbox_absdiff_max_mm", "elapsed_s"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: s.get(k, "") for k in fields} for s in sample])

    elapsed = [j["elapsed_s"] for j in jobs if isinstance(j.get("elapsed_s"), (int, float))]
    rcs = sorted({j.get("rc") for j in jobs}, key=lambda x: (x is None, x))
    summary = {
        "parameters": {"n_distance": 20000, "n_thickness": 2000, "seed": SEED,
                       "jobs": args.jobs, "parallelism_P": args.parallelism,
                       "outlier_mm": 5.0, "bbox_absdiff_gate_mm": 3.0,
                       "part_cap": 42, "priority": PRIORITY},
        "rules": {
            "ERROR": "rc not in (0,124) or notes.failures non-empty or manifest missing",
            "INCOMPLETE": "rc == 124",
            "GATE_FAIL": "one record per failed gate among " + ",".join(GATES),
            "COACD_FAIL:ladder_exhausted": "coacd failed and adjudicable",
            "COACD_NA:thin_wall": "coacd not adjudicable and thickness_median < 0.01*diagonal",
            "COACD_NA:other": "coacd not adjudicable otherwise",
            "SANITY:part_cap_hit": "chosen part count == 42",
            "SANITY:bbox_inflation_abs": "any axis |collision-visual| > 3.0 mm",
            "SANITY:c2v_interior": "c2v p95 > 5 mm and inside-bbox outlier fraction >= 0.5",
            "UNCLASSIFIED": "descriptor error",
            "PASS_CLEAN": "none of the above",
            "channel": "PASS_CLEAN -> ADMITTED_STANDARD, else QUARANTINE",
        },
        "sampling": dict({"rule": "stratified by diagonal terciles, n=15; <=19 -> all; "
                                   "plus 4 risk picks"}, **sample_meta),
        "counts": {"items": len(jobs), "ADMITTED_STANDARD": len(admitted),
                   "QUARANTINE": len(jobs) - len(admitted),
                   "main_signature": {k: len(v) for k, v in sorted(classes.items())}},
        "timing": {"wall_seconds": round(time.time() - t0, 1),
                   "per_item_seconds_p50": (float(np.percentile(elapsed, 50)) if elapsed else None),
                   "per_item_seconds_p90": (float(np.percentile(elapsed, 90)) if elapsed else None),
                   "per_item_seconds_max": (float(np.max(elapsed)) if elapsed else None),
                   "rc_distribution": {str(r): sum(1 for j in jobs if j.get("rc") == r)
                                       for r in rcs}},
        "per_item": [{k: j.get(k) for k in ("id", "rc", "elapsed_s", "signatures",
                                            "main_signature", "channel", "chosen_threshold",
                                            "chosen_part_count", "c2v_p95_mm",
                                            "bilateral_p95_mm", "thickness_median_mm",
                                            "diagonal_mm", "bbox_absdiff_max_mm",
                                            "c2v_far_inside_bbox_frac", "triage_error")}
                     for j in jobs],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("items", len(jobs), "admitted", len(admitted), "quarantine", len(jobs) - len(admitted),
          "sample", len(sample))
    for k, v in sorted(classes.items()):
        print(f"  {k}: {len(v)}")


if __name__ == "__main__":
    main()
