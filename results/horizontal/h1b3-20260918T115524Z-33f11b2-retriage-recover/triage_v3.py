#!/usr/bin/env python3
"""H1b-3 B: re-triage the 85 H1b-2 assets under the v3 rules.

Read-only: the H1b-2 triage table and the per-asset manifests are never written.
The rules come from the card verbatim; the tags never change a channel.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CPU_GATES = ["watertight", "scale", "frame", "collision", "mass", "friction"]
ARTICULATED_PREFIXES = ("037", "050", "059")
CAP = 42
C2V_MM = 5.0
BBOX_MM = 3.0

CAUSE_PATTERNS = (
    ("expected one textured.obj", "SOURCE_DEFECT"),
    ("numerical convexity repair exceeds limits", "COACD_REPAIR_REFUSED"),
    ("mesh volume is too small", "MJCF_DEGENERATE_PART"),
)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def rejection_code(manifest_path: Path):
    """The H0y reason code for a H1b-2 failure, or None."""
    if not manifest_path.is_file():
        return None
    notes = json.loads(manifest_path.read_text()).get("notes", {})
    notes = json.loads(notes) if isinstance(notes, str) else notes
    text = json.dumps(notes.get("failures") or [], ensure_ascii=False)
    for pattern, code in CAUSE_PATTERNS:
        if pattern in text:
            return code
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triage", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--v2", required=True, help="H1a-2 triage_v2.csv (the reason column)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry = Path(args.registry)
    rows = list(csv.DictReader(Path(args.triage).open()))
    v2 = {r["id"]: r for r in csv.DictReader(Path(args.v2).open())}

    classified = []
    for r in rows:
        oid = r["id"]
        rec = {"id": oid, "old_channel": r.get("channel", ""),
               "symptom": r.get("main_signature", ""),
               "chosen_part_count": num(r.get("chosen_part_count")),
               "c2v_p95_mm": num(r.get("c2v_p95_mm")),
               "c2v_far_inside_bbox_frac": num(r.get("c2v_far_inside_bbox_frac")),
               "bbox_absdiff_max_mm": num(r.get("bbox_absdiff_max_mm")),
               "thickness_ratio": num(r.get("thickness_over_diag")),
               "diagonal_mm": num(r.get("diagonal_mm"))}
        try:
            gates = json.loads(r.get("gate_passed") or "{}")
        except json.JSONDecodeError:
            gates = {}
        rec["gates"] = gates
        rec["coacd_passed"] = r.get("coacd_passed")
        code = rejection_code(registry / oid / "manifest.json")
        rec["rejection_code"] = code or ""
        cpu_ok = (all(gates.get(g) is True for g in CPU_GATES)
                  and r.get("coacd_passed") == "True")
        if code:
            rec["channel"] = "REJECTED"
        elif not gates:
            rec["channel"] = "REJECTED"
            rec["rejection_code"] = rec["rejection_code"] or "NO_MANIFEST"
        elif cpu_ok:
            rec["channel"] = "ADMITTED_STANDARD"
        else:
            rec["channel"] = "QUARANTINE"

        tags = []
        if rec["channel"] == "ADMITTED_STANDARD":
            if rec["chosen_part_count"] == CAP:
                tags.append("CAP_HIT")
            if (rec["c2v_p95_mm"] is not None and rec["c2v_p95_mm"] > C2V_MM
                    and (rec["c2v_far_inside_bbox_frac"] or 0) >= 0.5):
                tags.append("C2V_INTERIOR")
            if (rec["bbox_absdiff_max_mm"] or 0) > BBOX_MM:
                tags.append("BBOX_INFLATION")
        if oid.startswith(ARTICULATED_PREFIXES):
            tags.append("ARTICULATED_CANDIDATE")
        rec["tags"] = ";".join(tags)
        rec["reason"] = (v2.get(oid, {}).get("cause") or
                         (rec["rejection_code"] if rec["rejection_code"] else
                          ("coacd 不可裁决" if r.get("coacd_passed") != "True" else "门禁未过")))
        rec["ingested"] = r.get("ingested", "")
        classified.append(rec)

    columns = ["id", "channel", "tags", "reason", "symptom", "old_channel",
               "chosen_part_count", "c2v_p95_mm", "c2v_far_inside_bbox_frac",
               "bbox_absdiff_max_mm", "thickness_ratio", "diagonal_mm",
               "coacd_passed", "rejection_code", "ingested"]
    with (out / "triage_v3.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for rec in classified:
            w.writerow(rec)

    diff = []
    for rec in classified:
        changed = rec["old_channel"] != rec["channel"]
        diff.append({"id": rec["id"], "old_channel": rec["old_channel"],
                     "new_channel": rec["channel"],
                     "changed": changed,
                     "why": ("" if not changed else
                             ("H1b-2 的 SANITY/ERROR 主签名一律隔离；v3 只按七项 CPU 门禁定通道"
                              + (f"（带标记 {rec['tags']}）" if rec["tags"] else "")))})
    with (out / "triage_diff.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "old_channel", "new_channel",
                                           "changed", "why"])
        w.writeheader()
        w.writerows(diff)

    channels, tags = {}, {}
    for rec in classified:
        channels[rec["channel"]] = channels.get(rec["channel"], 0) + 1
        for t in filter(None, rec["tags"].split(";")):
            tags[t] = tags.get(t, 0) + 1
    transitions = {}
    for d in diff:
        if d["changed"]:
            transitions[f"{d['old_channel']}->{d['new_channel']}"] = \
                transitions.get(f"{d['old_channel']}->{d['new_channel']}", 0) + 1
    summary = {"rules": {"ADMITTED_STANDARD": "all seven CPU gates PASS",
                         "QUARANTINE": "any CPU gate fails or coacd not adjudicable",
                         "REJECTED": "structured rejection code or no manifest",
                         "tags": "CAP_HIT=42 hulls, C2V_INTERIOR=c2v p95>5mm & inside "
                                 "bbox>=0.5, BBOX_INFLATION=axis diff>3mm, "
                                 "ARTICULATED_CANDIDATE=manual list"},
               "channels": channels, "tags": tags, "transitions": transitions,
               "members": {ch: sorted(r["id"] for r in classified if r["channel"] == ch)
                           for ch in sorted(channels)}}
    (out / "channel_summary_v3.json").write_text(json.dumps(summary, indent=2,
                                                            ensure_ascii=False))
    print("channels:", channels)
    print("tags:", tags)
    print("transitions:", transitions)
    admitted = [r for r in classified if r["channel"] == "ADMITTED_STANDARD"]
    cap_hit = [r for r in admitted if "CAP_HIT" in r["tags"].split(";")]
    recovered = [d for d in diff if d["old_channel"] == "QUARANTINE"
                 and d["new_channel"] == "ADMITTED_STANDARD"]
    reverse = [d for d in diff if d["old_channel"] == "ADMITTED_STANDARD"
               and d["new_channel"] != "ADMITTED_STANDARD"]
    verdicts = {
        "B-H1": {"ok": len(admitted) == 55, "count": len(admitted)},
        "B-H2": {"ok": len(cap_hit) == 10
                        and all(r["coacd_passed"] == "True" for r in cap_hit),
                 "count": len(cap_hit)},
        "B-H3": {"ok": channels.get("QUARANTINE") == 24 and channels.get("REJECTED") == 6,
                 "quarantine": channels.get("QUARANTINE"),
                 "rejected": channels.get("REJECTED")},
        "B-H4": {"ok": len(recovered) == 33 and not reverse,
                 "recovered": len(recovered), "reverse": len(reverse)},
    }
    (out / "predictions_v3.json").write_text(json.dumps(verdicts, indent=2,
                                                        ensure_ascii=False))
    for k, v in verdicts.items():
        print(k, "成立" if v["ok"] else "不成立", v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
