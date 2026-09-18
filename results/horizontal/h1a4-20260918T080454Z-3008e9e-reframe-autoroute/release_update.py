#!/usr/bin/env python3
"""H1a-4 D: refresh release-001's gate-8 fields from THIS card's run."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path("<lxc>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "pipeline" / "assets"))
sys.path.insert(0, str(REPO / "pipeline"))

from ingest_contracts import GateResult, assert_gate_result_current  # noqa: E402

CPU_GATES = ["watertight", "scale", "frame", "coacd", "collision", "mass", "friction"]


def verify_stamps(registry: Path, oid: str, rows: list) -> bool:
    path = registry / oid / "manifest.json"
    if not path.is_file():
        rows.append({"id": oid, "gate": "-", "passed": "", "stamp_ok": False,
                     "reason": "manifest missing"})
        return False
    asset = next(iter(json.loads(path.read_text()).get("assets", {}).values()))
    gates = asset.get("gates", {})
    ok = True
    for gate in CPU_GATES:
        entry = gates.get(gate)
        if entry is None:
            rows.append({"id": oid, "gate": gate, "passed": "", "stamp_ok": False,
                         "reason": "gate absent"})
            ok = False
            continue
        result = GateResult(gate=entry.get("gate", gate),
                            passed=bool(entry.get("passed")),
                            measured=entry.get("measured", {}),
                            threshold=entry.get("threshold", {}),
                            detail=entry.get("detail", ""))
        stamp_ok, reason = True, ""
        try:
            assert_gate_result_current(result)
        except ValueError as exc:
            stamp_ok, reason = False, str(exc)
        if not stamp_ok or not result.passed:
            ok = False
        rows.append({"id": oid, "gate": gate, "passed": bool(result.passed),
                     "stamp_ok": stamp_ok, "reason": reason})
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--gate8", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out-checks", required=True)
    args = ap.parse_args()
    release_dir = Path(args.release_dir)
    release = json.loads((release_dir / "release.json").read_text())
    gate8 = json.loads(Path(args.gate8).read_text())
    by_body = {r["body"]: r for r in gate8["assets"]}
    floor = gate8["baseline_mae_max"]
    baselines = [r["body"] for r in gate8["baseline"]]

    def g8(oid):
        r = by_body.get(f"ycb_{oid}")
        if r is None:
            return {"passed": None, "detail": "no gate-8 row for this asset"}
        verdict = gate8["render_gate"][r["body"]]
        return {"passed": bool(verdict["passed"]), "detail": verdict["detail"],
                "mae_object": r["mae_object"], "cpu_std": r["cpu_std"],
                "object_pixel_fraction": r.get("object_fraction_segment",
                                               r["object_pixel_fraction"]),
                "camera_fill": r.get("camera_fill"),
                "camera_refit_applied": r.get("camera_refit_applied"),
                "camera_body_lookup": r.get("camera_body_lookup")}

    # every asset that is either in assets or in holds with a GATE8_FAIL reason
    # is a candidate; 044_flat_screwdriver comes back from holds.
    candidates = {a["id"]: a for a in release["assets"]}
    holds = []
    promoted = []
    for hold in release["holds"]:
        if "GATE8_FAIL" in (hold.get("reasons") or []):
            oid = hold["id"]
            manifest = Path(args.registry) / oid / "manifest.json"
            if manifest.is_file():
                candidates[oid] = {"id": oid, "origin": "GATE8_REINSTATED"}
                promoted.append(oid)
            continue
        holds.append(hold)

    kept, moved = [], []
    for oid, asset in candidates.items():
        info = g8(oid)
        asset["gate8"] = info
        (kept if info["passed"] else moved).append(asset)
    for asset in moved:
        holds.append({"id": asset["id"], "reasons": ["GATE8_FAIL"],
                      "note": "门禁 8 未通过：" + str(asset["gate8"].get("detail", ""))[:200]})
    release["assets"] = sorted(kept, key=lambda a: a["id"])
    release["holds"] = holds
    release["gate8"] = "VERIFIED (H1a-4)"
    release["gate8_run"] = {"floor": floor, "baseline": baselines, "nworld": 64,
                            "steps": 200, "camera_fill": gate8.get("camera_fill"),
                            "refit_assets": [r["body"] for r in gate8["assets"]
                                             if r.get("camera_refit_applied")]}
    signed = dict(release.get("signed_off") or {})
    signed.update({"by": "负责人", "at": "2026-09-18", "card": "H1a-4",
                   "gates": "1-8"})
    signed["regated_at"] = "2026-09-18"
    release["signed_off"] = signed

    rows, all_ok = [], True
    for asset in release["assets"]:
        if not verify_stamps(Path(args.registry), asset["id"], rows):
            all_ok = False
            print("STAMP VERIFY FAILED:", asset["id"])
    with Path(args.out_checks).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "gate", "passed", "stamp_ok", "reason"])
        w.writeheader()
        w.writerows(rows)

    print("assets:", len(release["assets"]), "holds:", len(release["holds"]))
    print("reinstated from holds (gate8 PASS):", promoted)
    print("moved to holds (gate8 FAIL):", [a["id"] for a in moved])
    print("stamp rows:", len(rows),
          "all stamp_ok:", all(r["stamp_ok"] is True for r in rows),
          "all passed:", all(r["passed"] is True for r in rows))
    if not all_ok or not rows or any(r["stamp_ok"] is not True or r["passed"] is not True
                                     for r in rows):
        print("NOT UPDATING")
        return 1
    (release_dir / "release.json").write_text(json.dumps(release, indent=2,
                                                         ensure_ascii=False))
    print("wrote", release_dir / "release.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
