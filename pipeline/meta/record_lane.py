#!/usr/bin/env python3
"""Write a run's `RunRecord` next to its log. Exits non-zero if it cannot.

A separate file rather than a heredoc inside `run_residual.sh`: the inline
version could not be tested, and the first attempt at making it fail hard
produced a duplicated invocation and a stray `true <<'PY'` that `bash -n`
accepted.

⚠️ **Failure here is a hard failure by design.** An unrecorded lane means this
run's numbers cannot later be told apart from the other lane's, and both lanes
emit identical metric keys. A `WARN` line at the end of a finished run is
exactly what gets scrolled past.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from training_lane import RunRecord  # noqa: E402

USAGE = "record_lane.py <log> <out.json> <verdict> <steps> <budget>"


def main(argv) -> int:
    if len(argv) != 6:
        print(f"usage: {USAGE}", file=sys.stderr)
        return 2
    log, out, verdict, steps, budget = argv[1:6]
    try:
        rec = RunRecord.from_log(os.path.basename(log), log, verdict=verdict,
                                 steps=int(steps), budget=int(budget))
    except Exception as exc:                                       # noqa: BLE001
        print(f"LANE RECORD FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 9
    rec.to_json(out)
    print(f"lane={rec.lane} record={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
