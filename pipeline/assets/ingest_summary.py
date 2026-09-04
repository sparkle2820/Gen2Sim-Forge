#!/usr/bin/env python3
"""Turn an ingest log into per-asset verdicts, where ABSENCE is never a pass.

## The defect this exists for

The first tally of the GSO run reported "5 assets passed". It was written the
obvious way -- scan for `[FAIL]` lines, and an asset with none of them passed.
Measured against the same log by hand, the real number was **2**. The other
three were:

    one asset whose zip was corrupt      -> crashed before any gate ran
    one asset whose CoACD invocation died -> crashed before any gate ran
    one asset still being processed       -> log simply stopped mid-way

None of them had a `[FAIL]` line, because none of them got far enough to
produce one. **The summariser read silence as success.**

That is the same shape as three defects already paid for in this repo:

    check_collision           a "rejection" that was really a TypeError
    audit_texture_uv_coverage "0% of 0 visible textured geoms" -- a clean 0%
                              computed over an empty set
    this module               a clean pass computed over an absent result

and the same shape the coordinator hit three times in one investigation (a
probe in a file that never ran, a summary in a hook that was never called, a
summary gated behind "something must go wrong first"). In every case the
mechanism never executed and its silence was read as a negative finding.

## The rule

    PASS requires the PRESENCE of every required verdict.
    Not the absence of failures.

`summarize()` therefore reports four states, and three of them are not PASS:

    PASS        every required gate ran and every one passed
    FAIL        every required gate ran and at least one refused
    INCOMPLETE  the asset started and the log ends before all gates ran
    ERROR       the asset raised before finishing

⚠ INCOMPLETE and ERROR are deliberately NOT folded into FAIL. "we refused this
asset" and "we never found out" are different claims, and collapsing them is
how a batch job's crash rate disappears into its rejection rate.
"""
from __future__ import annotations

import re
import sys
from typing import Dict, Iterable, List, Optional

ASSET_START = re.compile(r"^=== (\S+)")
GATE_LINE = re.compile(r"^\s*\[(PASS|FAIL)\]\s+(\w+)")
ERROR_LINE = re.compile(r"^\s*!!\s+(\S+?):\s*(.*)$")
# ⚠ Anchored to an INDENTED per-asset line. The unanchored version matched the
# run's own trailing summary -- `接入 71；按 P1 规则跳过（已拥有）6；失败 3` --
# and, because `current` still pointed at the last asset parsed, marked that
# asset SKIPPED. One real PASS was lost that way (44 reported, 45 true). Same
# family as everything else in this module: a GLOBAL line read as a per-asset
# verdict.
SKIP_LINE = re.compile(r"^\s+(?:->|→)\s*.*(?:P1 规则跳过|skipped as duplicate)")
# Everything after the run's own summary banner belongs to no asset.
SUMMARY_BOUNDARY = re.compile(r"^={10,}\s*$")

# The gates an ingest log is expected to contain. `render` is excluded because
# it is produced by a separate pass (`verify_ycb_mjwarp.py`) and demanding it
# here would mark every asset INCOMPLETE -- a completeness check that is always
# unsatisfiable teaches people to ignore it.
CPU_GATES = ("watertight", "scale", "frame", "coacd", "collision", "mass", "friction")

PASS, FAIL, INCOMPLETE, ERROR, SKIPPED = "PASS", "FAIL", "INCOMPLETE", "ERROR", "SKIPPED"


def summarize(lines: Iterable[str],
              required: Iterable[str] = CPU_GATES) -> Dict[str, dict]:
    """Per-asset verdict. Requires every gate in `required` to be PRESENT."""
    required = tuple(required)
    out: Dict[str, dict] = {}
    current: Optional[str] = None
    for raw in lines:
        line = raw.rstrip("\n")
        if SUMMARY_BOUNDARY.match(line):
            current = None      # the global summary starts here; attribute nothing
            continue
        m = ASSET_START.match(line)
        if m:
            current = m.group(1)
            out.setdefault(current, {"gates": {}, "error": None, "skipped": False})
            continue
        if current is None:
            continue
        e = ERROR_LINE.match(line)
        if e:
            # the error names its own asset; trust that over positional state
            name = e.group(1)
            target = next((k for k in out if k.endswith(name) or name in k), current)
            out[target]["error"] = e.group(2)
            continue
        if SKIP_LINE.search(line):
            out[current]["skipped"] = True
            continue
        g = GATE_LINE.match(line)
        if g:
            out[current]["gates"][g.group(2)] = (g.group(1) == "PASS")

    for name, rec in out.items():
        seen = rec["gates"]
        missing = [g for g in required if g not in seen]
        failed = [g for g, ok in seen.items() if not ok]
        if rec["skipped"]:
            rec["status"] = SKIPPED
        elif rec["error"]:
            rec["status"] = ERROR
        elif missing:
            # ⚠ this branch is the whole point of the module
            rec["status"] = INCOMPLETE
        elif failed:
            rec["status"] = FAIL
        else:
            rec["status"] = PASS
        rec["missing_gates"] = missing
        rec["failed_gates"] = sorted(failed)
    return out


def tally(summary: Dict[str, dict]) -> Dict[str, int]:
    t = {PASS: 0, FAIL: 0, INCOMPLETE: 0, ERROR: 0, SKIPPED: 0}
    for rec in summary.values():
        t[rec["status"]] += 1
    return t


def format_report(summary: Dict[str, dict], width: int = 54) -> str:
    rows = []
    for name, rec in sorted(summary.items()):
        detail = ""
        if rec["status"] == FAIL:
            detail = " ".join(rec["failed_gates"])
        elif rec["status"] == INCOMPLETE:
            detail = "missing: " + " ".join(rec["missing_gates"])
        elif rec["status"] == ERROR:
            detail = (rec["error"] or "")[:60]
        rows.append(f"  {name[:width]:<{width}} {rec['status']:<11} {detail}")
    t = tally(summary)
    rows.append("")
    rows.append(f"  total={sum(t.values())}  " +
                "  ".join(f"{k}={v}" for k, v in t.items()))
    rows.append("  ⚠ PASS 只在【全部门禁都出现过且都通过】时给出；"
                "INCOMPLETE/ERROR 不计入 FAIL，也绝不计入 PASS")
    return "\n".join(rows)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--json")
    a = ap.parse_args()
    with open(a.log, errors="ignore") as fh:
        s = summarize(fh)
    print(format_report(s))
    if a.json:
        import json
        json.dump(s, open(a.json, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
