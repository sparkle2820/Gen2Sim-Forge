#!/usr/bin/env python3
"""H1a-3 F2: sign ycb-release-001 off against THIS card's gate-8 run."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path("<lxc>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "pipeline" / "assets"))
sys.path.insert(0, str(REPO / "pipeline"))

from ingest_contracts import (          # noqa: E402
    GATE_SUITE_SEMANTIC_SHA256,
    GATE_SUITE_VERSION,
    GateResult,
    assert_gate_result_current,
)

CPU_GATES = ["watertight", "scale", "frame", "coacd", "collision", "mass", "friction"]


def first_asset(manifest: dict) -> dict:
    return next(iter(manifest.get("assets", {}).values()))


def verify_stamps(registry: Path, oid: str, rows: list) -> bool:
    path = registry / oid / "manifest.json"
    if not path.is_file():
        rows.append({"id": oid, "gate": "-", "passed": "", "stamp_ok": False,
                     "reason": "manifest missing"})
        return False
    gates = first_asset(json.loads(path.read_text())).get("gates", {})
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
    ap.add_argument("--merged", required=True)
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
            return {"passed": None, "detail": "no gate-8 row"}
        verdict = gate8["render_gate"][r["body"]]
        return {"passed": bool(verdict["passed"]), "detail": verdict["detail"],
                "mae_object": r["mae_object"], "cpu_std": r["cpu_std"],
                "object_pixel_fraction": r["object_pixel_fraction"],
                "camera_fit": r.get("camera_fit"),
                "camera_fit_diag": r.get("camera_fit_diag")}

    kept, moved = [], []
    ok = True
    for asset in release["assets"]:
        info = g8(asset["id"])
        asset["gate8"] = info
        if info["passed"]:
            kept.append(asset)
        else:
            moved.append(asset)
    for asset in moved:
        release["holds"].append({
            "id": asset["id"],
            "reasons": ["GATE8_FAIL"],
            "note": "门禁 8 未通过：" + str(asset["gate8"].get("detail", ""))[:200],
        })
    release["assets"] = kept
    release["gate8"] = "VERIFIED (H1a-3)"
    release["gate8_run"] = {"floor": floor, "baseline": baselines,
                            "nworld": 64, "steps": 200, "camera_fit": 4.0}
    release["signed_off"] = {"by": "负责人", "at": "2026-09-18", "card": "H1a-3",
                             "gates": "1-8", "identity": Path(args.merged).name}

    rows = []
    all_ok = True
    for asset in kept:
        if not verify_stamps(Path(args.registry), asset["id"], rows):
            all_ok = False
            print("STAMP VERIFY FAILED:", asset["id"])
    with Path(args.out_checks).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "gate", "passed", "stamp_ok", "reason"])
        w.writeheader()
        w.writerows(rows)

    print("signed assets:", len(kept), "moved to holds:", len(moved),
          [a["id"] for a in moved])
    print("gate_suite:", GATE_SUITE_VERSION, GATE_SUITE_SEMANTIC_SHA256[:16])
    print("stamp rows:", len(rows), "all stamp_ok:", all(r["stamp_ok"] for r in rows),
          "all passed:", all(r["passed"] for r in rows))
    if not all_ok or any(r["stamp_ok"] is not True or r["passed"] is not True for r in rows):
        print("NOT SIGNING")
        return 1
    (release_dir / "release.json").write_text(
        json.dumps(release, indent=2, ensure_ascii=False))
    print("wrote", release_dir / "release.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
