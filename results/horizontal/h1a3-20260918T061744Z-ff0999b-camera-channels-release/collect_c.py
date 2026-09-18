#!/usr/bin/env python3
"""H1a-3 C: summarise both channels into one JSON (run on the LXC)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

run, derived, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

CHANNELS = [("complex", "C1-status.tsv", "complex"),
            ("cups", "C2-status.tsv", "thin")]

data = {}
for channel, status_name, work_channel in CHANNELS:
    status_path = run / "logs" / status_name
    rows = []
    if not status_path.is_file():
        continue
    for line in status_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        rec = {"id": parts[0], "profile": parts[1], "rc": parts[2],
               "seconds": float(parts[3]), "peak_kb": None,
               "ingested": parts[-1]}
        for part in parts:
            if part.startswith("peak_kb="):
                value = part.split("=", 1)[1]
                rec["peak_kb"] = int(value) if value.isdigit() else None
        ladder_path = derived / work_channel / "coacd" / rec["id"] / "ladder.json"
        ladder = json.loads(ladder_path.read_text()) if ladder_path.is_file() else []
        rec["ladder"] = "; ".join(
            "t=%g %s parts=%s" % (a["threshold"], a["status"], a["part_count"])
            for a in ladder)
        chosen = next((a for a in ladder if a["status"] == "PASS"), None)
        if chosen is None and ladder:
            fails = [a for a in ladder if a["status"] == "FAIL"]
            chosen = fails[-1] if fails else ladder[-1]
        rec["chosen_parts"] = chosen["part_count"] if chosen else None
        rec["chosen_status"] = chosen["status"] if chosen else None
        rec["norm_hausdorff"] = (chosen or {}).get("normalized_hausdorff")
        rows.append(rec)
    data[channel] = sorted(rows, key=lambda r: r["id"])

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
for channel, rows in data.items():
    parts = [r["chosen_parts"] for r in rows if isinstance(r["chosen_parts"], int)]
    print(f"{channel}: items={len(rows)} chosen_parts={parts} "
          f"median={sorted(parts)[len(parts)//2] if parts else None}")
    print("  ids:", [r["id"] for r in rows])
