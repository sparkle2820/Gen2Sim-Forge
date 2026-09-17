#!/usr/bin/env python3
"""H0y R: build the ycb-release-001 manifest and verify every stamp.

The verification path deliberately does NOT add a manifest reader to
`pipeline/`: it reads the JSON itself, rebuilds each bundled gate dict into a
`GateResult`, and calls the shipped `assert_gate_result_current` -- which is the
code under test in this card, because the 40 released assets carry v2 stamps
and only the new equivalent-stamp set lets them stay valid.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path("<lxc>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "pipeline" / "assets"))
sys.path.insert(0, str(REPO / "pipeline"))

from ingest_contracts import (          # noqa: E402
    GATE_SUITE_SEMANTIC_SHA256,
    GATE_SUITE_VERSION,
    GateResult,
    assert_gate_result_current,
)

SOURCE_RUN = "h1b2-20260916T160041Z"
DECIDED_BY = "负责人"
DECIDED_AT = "2026-09-17"

# H1b-2 ADMITTED_STANDARD, minus 037_scissors / 037-a_scissors / 037-b_scissors
# (audit fail + articulated) and 030_fork (fine-structure filled).
ADMITTED_STANDARD = [
    "008_pudding_box", "009_gelatin_box", "014_lemon", "016_pear", "017_orange",
    "026_sponge", "036_wood_block", "040_large_marker", "044_flat_screwdriver",
    "053_mini_soccer_ball", "054_softball", "055_baseball", "056_tennis_ball",
    "057_racquetball", "058_golf_ball", "063-b_marbles",
    "071-c_nine_hole_peg_test", "072-d_toy_airplane",
]

# SANITY:c2v_interior class, minus 038_padlock (held by the 2026-09-17 ruling).
C2V_INTERIOR_VISUAL_OK = [
    "002_master_chef_can", "003_cracker_box", "004_sugar_box", "006_mustard_bottle",
    "007_tuna_fish_can", "010_potted_meat_can", "011_banana", "012_strawberry",
    "013_apple", "015_peach", "018_plum", "019_pitcher_base", "021_bleach_cleanser",
    "022_windex_bottle", "035_power_drill", "043_phillips_screwdriver",
    "061_foam_brick", "070-b_colored_wood_blocks", "071-b_nine_hole_peg_test",
    "071_nine_hole_peg_test", "072-b_toy_airplane",
]

HOLDS = [
    {"id": "030_fork", "reasons": ["FINE_STRUCTURE_FILLED"],
     "note": "叉齿间隙被碰撞体填上；阶梯停在 0.03、7 片"},
    {"id": "037_scissors", "reasons": ["AUDIT_FAIL", "ARTICULATED_CANDIDATE"],
     "note": "抽样审核不通过，且属于有可动部件的资产"},
    {"id": "037-a_scissors", "reasons": ["AUDIT_FAIL", "ARTICULATED_CANDIDATE"],
     "note": "抽样审核不通过，且属于有可动部件的资产"},
    {"id": "037-b_scissors", "reasons": ["AUDIT_FAIL", "ARTICULATED_CANDIDATE"],
     "note": "负责人 2026-09-17 追加裁决：与 037-a 处理方式一致，不予放行"},
    {"id": "038_padlock", "reasons": ["AUDIT_FAIL", "ARTICULATED_CANDIDATE"],
     "note": "负责人 2026-09-17 追加裁决：与 037-a 处理方式一致，不予放行"},
]

QUARANTINE_TAGS = {
    "ARTICULATED_CANDIDATE": ["059_chain", "050_medium_clamp", "051_large_clamp",
                              "052_extra_large_clamp"],
}

CPU_GATES = ["watertight", "scale", "frame", "coacd", "collision", "mass", "friction"]


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_asset(manifest: dict) -> dict:
    assets = manifest.get("assets") or {}
    return next(iter(assets.values()))


def verify(registry: Path, oid: str, rows: list) -> bool:
    """Re-assert every gate stamp on this asset. Returns True when all pass."""
    manifest_path = registry / oid / "manifest.json"
    ok = True
    if not manifest_path.is_file():
        rows.append({"id": oid, "gate": "-", "passed": "", "stamp_ok": False,
                     "reason": "manifest missing"})
        return False
    manifest = json.loads(manifest_path.read_text())
    asset = first_asset(manifest)
    gates = asset.get("gates", {})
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
        reason = ""
        stamp_ok = True
        try:
            assert_gate_result_current(result)
        except ValueError as exc:
            stamp_ok = False
            reason = str(exc)
        passed = bool(result.passed)
        if not stamp_ok or not passed:
            ok = False
        rows.append({"id": oid, "gate": gate, "passed": passed,
                     "stamp_ok": stamp_ok, "reason": reason})
    return ok


def stamp_of(manifest: dict, gate: str) -> dict:
    entry = (first_asset(manifest).get("gates", {}) or {}).get(gate, {})
    threshold = entry.get("threshold", {}) or {}
    return {"version": threshold.get("_gate_suite_version"),
            "sha256": threshold.get("_gate_suite_semantic_sha256")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    registry = Path(args.registry)
    work = Path(args.work)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    planned = ([{"id": i, "origin": "ADMITTED_STANDARD"} for i in ADMITTED_STANDARD]
               + [{"id": i, "origin": "C2V_INTERIOR_VISUAL_OK"} for i in C2V_INTERIOR_VISUAL_OK])
    rows, assets, refused = [], [], []
    for item in planned:
        oid = item["id"]
        if verify(registry, oid, rows):
            manifest_path = registry / oid / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            mjcf = work / "mjcf" / oid / f"ycb_{oid}.xml"
            assets.append({
                "id": oid,
                "source_run": SOURCE_RUN,
                "origin": item["origin"],
                "manifest_rel": f"registry/ycb-{SOURCE_RUN}/{oid}/manifest.json",
                "manifest_sha256": sha256_file(manifest_path),
                "mjcf_rel": f"derived/ycb/{SOURCE_RUN}/mjcf/{oid}/ycb_{oid}.xml",
                "mjcf_sha256": sha256_file(mjcf) if mjcf.is_file() else None,
                "gate_stamps": {g: stamp_of(manifest, g) for g in CPU_GATES},
            })
        else:
            refused.append(oid)

    with (out / "release_checks.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "gate", "passed", "stamp_ok", "reason"])
        w.writeheader()
        w.writerows(rows)

    release = {
        "release": "ycb-release-001",
        "decided_by": DECIDED_BY,
        "decided_at": DECIDED_AT,
        "gate_suite_current": {"version": GATE_SUITE_VERSION,
                               "sha256": GATE_SUITE_SEMANTIC_SHA256},
        "gates_verified": "1-7",
        "gate8": "PENDING (H1a-2)",
        "assets": assets,
        "holds": HOLDS,
        "quarantine_tags": QUARANTINE_TAGS,
    }
    identity = {}
    for oid in ("037_scissors", "037-a_scissors"):
        reg_path = registry / oid / "registry.json"
        man_path = registry / oid / "manifest.json"
        record = {"registry_key": None, "registry": {}, "manifest": {}}
        if reg_path.is_file():
            payload = json.loads(reg_path.read_text())
            if isinstance(payload, dict) and payload:
                key, entry = next(iter(payload.items()))
                record["registry_key"] = key
                record["registry"] = {f: entry.get(f) for f in
                                      ("geometry_hash", "visual_mesh_sha256",
                                       "collision_hash", "mjcf_sha256")}
        if man_path.is_file():
            manifest = json.loads(man_path.read_text())
            asset = first_asset(manifest)
            record["manifest"] = {f: asset.get(f) for f in
                                  ("geometry_hash", "visual_mesh_sha256")}
        identity[oid] = record
    same = {}
    for scope in ("registry", "manifest"):
        a = identity.get("037_scissors", {}).get(scope, {})
        b = identity.get("037-a_scissors", {}).get(scope, {})
        same[scope] = {f: (a.get(f) == b.get(f)) for f in set(a) | set(b)}
    release["identity_check_037_vs_037a"] = {"per_asset": identity,
                                             "fields_identical": same}

    if refused:
        print("REFUSED:", refused)
        print("release.json NOT written")
        return 1
    (out / "release.json").write_text(json.dumps(release, indent=2, ensure_ascii=False))
    print(f"assets={len(assets)} holds={len(HOLDS)} tags={sum(len(v) for v in QUARANTINE_TAGS.values())}")
    print("checks rows:", len(rows), "all stamp_ok:", all(r["stamp_ok"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
