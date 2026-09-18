#!/usr/bin/env python3
"""H1a-2 E: replay H1b-2 with a prefilter channel and a cause/symptom split.

Read-only: the H1b-2 triage table and derived meshes are never written to.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

INTERACTIVE_PREFIXES = ("037", "059", "050", "051", "052")
THIN_WALL_RATIO = 0.02
SOLIDITY_FLOOR = 0.5
COMPONENT_FLOOR = 3

CAUSE_PATTERNS = (
    ("expected one textured.obj", "SOURCE_DEFECT"),
    ("numerical convexity repair exceeds limits", "COACD_REPAIR_REFUSED"),
    ("mesh volume is too small", "MJCF_DEGENERATE_PART"),
)


def visual_obj(work: Path, oid: str) -> Path:
    hits = sorted((work / "extracted" / oid).glob("**/textured.obj"))
    if not hits:
        raise FileNotFoundError(f"no textured.obj for {oid}")
    return hits[0]


def cause_code(registry: Path, oid: str) -> str:
    """Map a H1b-2 failure string onto the H0y reason code that names it."""
    path = registry / oid / "manifest.json"
    if not path.is_file():
        return ""
    notes = json.loads(path.read_text()).get("notes", {})
    notes = json.loads(notes) if isinstance(notes, str) else notes
    text = json.dumps(notes.get("failures") or [], ensure_ascii=False)
    for pattern, code in CAUSE_PATTERNS:
        if pattern in text:
            return code
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triage", required=True, help="H1b-2 triage.csv")
    ap.add_argument("--work", required=True, help="H1b-2 derived work dir")
    ap.add_argument("--registry", required=True, help="H1b-2 registry dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    triage = list(csv.DictReader(Path(args.triage).open()))
    work, registry = Path(args.work), Path(args.registry)

    rows = []
    for rec in triage:
        oid = rec["id"]
        row = {"id": oid,
               "symptom": rec.get("main_signature", ""),
               "diagonal_mm": float(rec["diagonal_mm"]) if rec.get("diagonal_mm") else None,
               "thickness_median_mm": (float(rec["thickness_median_mm"])
                                       if rec.get("thickness_median_mm") else None),
               "n_vertices": None, "n_faces": None, "solidity": None,
               "solidity_reliable": None, "components": None, "prefilter_error": ""}
        if row["diagonal_mm"] and row["thickness_median_mm"]:
            row["thickness_ratio"] = row["thickness_median_mm"] / row["diagonal_mm"]
        else:
            row["thickness_ratio"] = None
        try:
            mesh = trimesh.load(visual_obj(work, oid), force="mesh", process=True)
            hull = mesh.convex_hull
            row["n_vertices"] = int(len(mesh.vertices))
            row["n_faces"] = int(len(mesh.faces))
            row["components"] = int(len(trimesh.graph.connected_components(
                mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))))
            row["solidity_reliable"] = bool(mesh.is_watertight and mesh.volume > 0)
            if hull.volume > 0:
                row["solidity"] = float(mesh.volume / hull.volume)
        except Exception as exc:                                    # noqa: BLE001
            row["prefilter_error"] = f"{type(exc).__name__}: {exc}"
        row["cause_code"] = cause_code(registry, oid)

        if oid.startswith(INTERACTIVE_PREFIXES):
            row["channel"] = "INTERACTIVE"
        elif row["thickness_ratio"] is not None and row["thickness_ratio"] < THIN_WALL_RATIO:
            row["channel"] = "THIN_WALL"
        elif ((row["solidity"] is not None and row["solidity"] < SOLIDITY_FLOOR)
              or (row["components"] is not None and row["components"] >= COMPONENT_FLOOR)):
            row["channel"] = "COMPLEX_RIGID"
        else:
            row["channel"] = "SIMPLE_RIGID"
        row["cause"] = row["cause_code"] or row["channel"]
        rows.append(row)

    columns = ["id", "channel", "cause", "cause_code", "symptom", "diagonal_mm",
               "thickness_median_mm", "thickness_ratio", "solidity",
               "solidity_reliable", "components", "n_vertices", "n_faces",
               "prefilter_error"]
    with (out / "triage_v2.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in columns})

    channels = {}
    for row in rows:
        channels.setdefault(row["channel"], []).append(row["id"])
    causes = {}
    for row in rows:
        causes.setdefault(row["cause"], []).append(row["id"])
    cross = {}
    for row in rows:
        cross.setdefault(row["channel"], {}).setdefault(row["symptom"], 0)
        cross[row["channel"]][row["symptom"]] += 1
    summary = {
        "rules": {"INTERACTIVE": f"id starts with one of {INTERACTIVE_PREFIXES}",
                  "THIN_WALL": f"thickness_median/diagonal < {THIN_WALL_RATIO}",
                  "COMPLEX_RIGID": (f"solidity < {SOLIDITY_FLOOR} or components >= "
                                    f"{COMPONENT_FLOOR}"),
                  "SIMPLE_RIGID": "everything else"},
        "channels": {k: {"count": len(v), "ids": sorted(v)} for k, v in sorted(channels.items())},
        "causes": {k: {"count": len(v), "ids": sorted(v)} for k, v in sorted(causes.items())},
        "cross_table": {k: dict(sorted(v.items(), key=lambda kv: -kv[1]))
                        for k, v in sorted(cross.items())},
    }
    (out / "channel_summary.json").write_text(json.dumps(summary, indent=2,
                                                         ensure_ascii=False))

    print("channels:", {k: len(v) for k, v in sorted(channels.items())})
    print("causes:", {k: len(v) for k, v in sorted(causes.items())})
    print("cross table:")
    for channel, symptoms in summary["cross_table"].items():
        print(" ", channel, symptoms)

    # ---- predictions
    by_id = {r["id"]: r for r in rows}
    e1_ids = [r["id"] for r in rows
              if r["symptom"] in ("SANITY:part_cap_hit", "COACD_FAIL:ladder_exhausted")]
    e1_ok = all(r["thickness_ratio"] is not None and r["thickness_ratio"] <= 0.05
                for r in rows if r["id"] in e1_ids)
    cups = [r for r in rows if r["id"].startswith("065-")]
    e2_ok = bool(cups) and all(r["channel"] == "THIN_WALL" for r in cups)
    admitted = [r["id"] for r in rows
                if (by_id[r["id"]].get("symptom") == "PASS_CLEAN")]
    simple_admitted = [i for i in admitted if by_id[i]["channel"] == "SIMPLE_RIGID"]
    e3_ok = len(simple_admitted) >= 15
    e4_ok = by_id.get("003_cracker_box", {}).get("channel") == "SIMPLE_RIGID"
    verdicts = {
        "E-H1": {"ok": bool(e1_ok), "n": len(e1_ids),
                 "detail": "part_cap_hit / ladder_exhausted 的件壁厚比全部 <= 0.05"},
        "E-H2": {"ok": bool(e2_ok), "n_cups": len(cups),
                 "detail": "10 只杯子全部落进 THIN_WALL"},
        "E-H3": {"ok": bool(e3_ok), "admitted": len(admitted),
                 "simple": len(simple_admitted), "detail": "标准入库中 SIMPLE_RIGID >= 15"},
        "E-H4": {"ok": bool(e4_ok),
                 "detail": f"003_cracker_box 通道 = {by_id.get('003_cracker_box', {}).get('channel')}"},
    }
    (out / "predictions.json").write_text(json.dumps(verdicts, indent=2, ensure_ascii=False))
    for k, v in verdicts.items():
        print(("  " + k), "成立" if v["ok"] else "不成立", v["detail"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
