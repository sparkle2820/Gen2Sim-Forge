#!/usr/bin/env python3
"""H1a-2 G: G-H1..G-H3 from the two channels' ladder files."""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

run = pathlib.Path(sys.argv[1])
derived = pathlib.Path(sys.argv[2])


def ladders(channel):
    out = {}
    for path in sorted((derived / channel / "coacd").glob("*/ladder.json")):
        try:
            out[path.parent.name] = json.loads(path.read_text())
        except Exception:                                            # noqa: BLE001
            pass
    return out


thin = ladders("thin")
complex_ = ladders("complex")

print("=== thin channel ladders ===")
at001 = []
for oid, ladder in sorted(thin.items()):
    text = " ".join("t=%g:%s/%s" % (a["threshold"], a["status"], a["part_count"])
                    for a in ladder)
    entry = next((a for a in ladder if abs(a["threshold"] - 0.01) < 1e-9), None)
    if entry is not None:
        at001.append((oid, entry["part_count"], entry["status"],
                      entry["normalized_hausdorff"]))
    print("  %-22s %s" % (oid, text))

parts = [p for _, p, _, _ in at001]
median = statistics.median(parts) if parts else None
measured = [1 for _, _, _, nh in at001 if nh is not None]
print()
print("0.01 rung attempted:", len(at001), "parts:", parts)
print("G-H1 median parts at the 0.01 rung:", median,
      "-> > 42 ?", bool(median is not None and median > 42))
print("G-H2 numeric fidelity at the 0.01 rung:", len(measured),
      "-> >= 8 ?", len(measured) >= 8)

print()
print("=== complex channel ladders ===")
ok = []
for oid, ladder in sorted(complex_.items()):
    text = " ".join("t=%g:%s/%s" % (a["threshold"], a["status"], a["part_count"])
                    for a in ladder)
    print("  %-28s %s" % (oid, text))
    if any(a["part_count"] is not None and a["part_count"] < 80
           and a["normalized_hausdorff"] is not None for a in ladder):
        ok.append(oid)
print()
print("G-H3 items with parts<80 and a measured value:", len(ok),
      "-> >= 5 ?", len(ok) >= 5)

summary = {
    "thin_rungs_at_0.01": len(at001),
    "thin_parts_at_0.01": parts,
    "thin_median_parts_at_0.01": median,
    "thin_measured_at_0.01": len(measured),
    "G-H1": bool(median is not None and median > 42),
    "G-H2": len(measured) >= 8,
    "complex_items_with_parts_lt_80_and_measured": len(ok),
    "G-H3": len(ok) >= 5,
}
(run / "g" / "predictions.json").write_text(json.dumps(summary, indent=2))
print()
print(json.dumps(summary, indent=2))
