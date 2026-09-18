#!/usr/bin/env python3
"""H1a-4 C2: collect the routing records for the review page (run on the LXC)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

run, derived, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
status = run / "logs" / "C-status.tsv"
data = {}
for line in status.read_text().splitlines() if status.is_file() else []:
    parts = line.split("\t")
    if len(parts) < 5:
        continue
    oid, rc, seconds = parts[0], parts[1], parts[2]
    rec = {"rc": rc, "seconds": float(seconds), "peak_kb": None,
           "ingested": parts[-1], "triggered": None, "reason": None,
           "thickness_ratio": None, "routed_to": None,
           "standard_part_count": None, "standard_status": None,
           "routed_part_count": None, "routed_status": None}
    for part in parts:
        if part.startswith("peak_kb="):
            value = part.split("=", 1)[1]
            rec["peak_kb"] = int(value) if value.isdigit() else None
    path = derived / "coacd" / oid / "ladder.json"
    if path.is_file():
        payload = json.loads(path.read_text())
        if isinstance(payload, dict):
            rec.update(payload.get("routing") or {})
            attempts = payload.get("attempts") or []
        else:                                     # a pre-H1a-4 strip
            attempts = payload
        rec["attempts"] = "; ".join(
            "t=%g %s parts=%s [%s]" % (a["threshold"], a["status"], a["part_count"],
                                       a.get("profile", "?")) for a in attempts)
    data[oid] = rec
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
for oid, rec in sorted(data.items()):
    print("%-22s rc=%s triggered=%s -> %s | std=%s/%s routed=%s/%s | peak=%s GiB | %ss"
          % (oid, rec["rc"], rec["triggered"], rec["routed_to"],
             rec["standard_part_count"], rec["standard_status"],
             rec["routed_part_count"], rec["routed_status"],
             round(rec["peak_kb"] / 1048576, 2) if rec["peak_kb"] else "-",
             round(rec["seconds"])))
print("attempts:", json.dumps({k: v.get("attempts") for k, v in sorted(data.items())},
                              ensure_ascii=False))
