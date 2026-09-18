#!/usr/bin/env python3
"""H1a-2 G: summarise the two channels into one JSON for the review page."""
from __future__ import annotations

import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
derived = Path(sys.argv[2])
registry = Path(sys.argv[3])
out = Path(sys.argv[4])

data = {}
for channel in ("thin", "complex"):
    status_path = run / "logs" / f"G-status-{channel}.tsv"
    rows = []
    if not status_path.is_file():
        continue
    for line in status_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        oid, profile, rc, seconds, ingested = parts[0], parts[1], parts[2], parts[3], parts[4]
        rec = {"id": oid, "channel": channel, "profile": profile, "rc": rc,
               "seconds": float(seconds), "ingested": ingested,
               "ladder": "", "chosen_parts": None, "coacd_norm_hausdorff": None,
               "coacd_status": None}
        ladder_path = derived / channel / "coacd" / oid / "ladder.json"
        if ladder_path.is_file():
            ladder = json.loads(ladder_path.read_text())
            rec["ladder"] = "; ".join(
                f"t={a['threshold']:g} {a['status']} parts={a['part_count']}"
                for a in ladder)
            chosen = next((a for a in ladder if a["status"] == "PASS"), None)
            if chosen is None and ladder:
                fails = [a for a in ladder if a["status"] == "FAIL"]
                chosen = fails[-1] if fails else ladder[-1]
            rec["chosen_parts"] = chosen["part_count"] if chosen else None
            rec["coacd_status"] = chosen["status"] if chosen else None
            rec["coacd_norm_hausdorff"] = (chosen or {}).get("normalized_hausdorff")
        rows.append(rec)
    data[channel] = sorted(rows, key=lambda r: r["id"])

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
for channel, rows in data.items():
    parts = [r["chosen_parts"] for r in rows if isinstance(r["chosen_parts"], int)]
    measured = [r for r in rows if r["coacd_norm_hausdorff"] is not None]
    print(f"{channel}: items={len(rows)} with_parts={len(parts)} "
          f"parts_median={sorted(parts)[len(parts)//2] if parts else None} "
          f"parts_max={max(parts) if parts else None} measured={len(measured)}")
    for r in rows:
        print(f"   {r['id']:<28} {r['profile']:<14} parts={r['chosen_parts']} "
              f"status={r['coacd_status']} nh={r['coacd_norm_hausdorff']} "
              f"{r['seconds']:.0f}s")
