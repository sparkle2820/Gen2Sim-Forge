#!/usr/bin/env python3
"""H1b-3 E: merge the ledger and draft release-002 (NOT signed)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path("<lxc>/cwmj-horizontal")
sys.path.insert(0, str(REPO / "pipeline" / "assets"))
sys.path.insert(0, str(REPO / "pipeline"))

import asset_registry as AR          # noqa: E402
import ingest_ycb as IY              # noqa: E402
from ingest_contracts import (       # noqa: E402
    GATE_SUITE_SEMANTIC_SHA256, GATE_SUITE_VERSION, GateResult,
    assert_gate_result_current,
)

CPU_GATES = ["watertight", "scale", "frame", "coacd", "collision", "mass", "friction"]
FIELDS = ("collision_hash", "visual_mesh_sha256", "mjcf_sha256", "upstream_archive_sha256")


def collect(src: Path) -> list:
    rows = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        rec = {"id": d.name, "status": "ok", "geometry_hash": None, "name": None,
               "n_vertices": None, "descriptor": None, "merge_status": "", "refusal": ""}
        for field in FIELDS:
            rec[field] = None
        try:
            reg = json.loads((d / "registry.json").read_text())
            key, entry = next(iter(reg.items()))
            rec["geometry_hash"] = key
            rec["name"] = entry.get("name")
            rec["n_vertices"] = entry.get("n_vertices")
            rec["descriptor"] = entry.get("descriptor")
            for field in FIELDS:
                rec[field] = entry.get(field)
        except Exception as exc:                                    # noqa: BLE001
            rec["status"] = "INCOMPLETE"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
    return rows


def stamps_and_pass(registry: Path, oid: str, checks: list, source_run: str) -> dict:
    path = registry / oid / "manifest.json"
    out = {"source_run": source_run, "gates": {}, "stamps": {}}
    if not path.is_file():
        return out
    asset = next(iter(json.loads(path.read_text()).get("assets", {}).values()))
    for gate in CPU_GATES:
        entry = (asset.get("gates") or {}).get(gate)
        if entry is None:
            continue
        result = GateResult(gate=entry.get("gate", gate), passed=bool(entry.get("passed")),
                            measured=entry.get("measured", {}),
                            threshold=entry.get("threshold", {}),
                            detail=entry.get("detail", ""))
        try:
            assert_gate_result_current(result)
            stamp_ok, reason = True, ""
        except ValueError as exc:
            stamp_ok, reason = False, str(exc)
        out["gates"][gate] = bool(result.passed)
        out["stamps"][gate] = {"version": (result.threshold or {}).get("_gate_suite_version"),
                               "sha256": (result.threshold or {}).get("_gate_suite_semantic_sha256")}
        checks.append({"id": oid, "gate": gate, "passed": bool(result.passed),
                       "stamp_ok": stamp_ok, "reason": reason})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1b2-registry", required=True)
    ap.add_argument("--release-001", required=True)
    ap.add_argument("--gate8", required=True)
    ap.add_argument("--triage-v3", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    registry = Path(args.h1b2_registry)
    release1 = json.loads(Path(args.release_001).read_text())
    gate8 = json.loads(Path(args.gate8).read_text())
    triage = {r["id"]: r for r in csv.DictReader(Path(args.triage_v3).open())}
    by_body = {r["body"]: r for r in gate8["assets"]}

    # ---- 1. merge the ledger over every ADMITTED_STANDARD asset
    admitted = sorted(i for i, r in triage.items() if r["channel"] == "ADMITTED_STANDARD")
    rows = [r for r in collect(registry) if r["id"] in set(admitted)]
    merged = out / "ycb-merged-h1b3"
    merged.mkdir(parents=True, exist_ok=True)
    reg_path = merged / "registry.json"
    reg = AR.AssetRegistry(str(reg_path))
    ident = AR.IdentityLedger(AR.identity_ledger_path(str(reg_path), None))
    merge_rows = []
    for rec in rows:
        if rec["status"] != "ok":
            continue
        kwargs = {"object_id_alias_of": "YCB:037-a_scissors"} if rec["id"] == "037_scissors" else {}
        try:
            verdicts = AR.record_ingested_asset_identity(
                ident, record_prefix=f"ycb:{rec['id']}", source="ycb", benchmark="YCB",
                upstream_lineage=["YCB"], geometry_hash=rec["geometry_hash"],
                collision_hash=rec["collision_hash"], object_id_namespace="YCB",
                canonical_object_id=rec["id"], source_object_id=rec["id"], **kwargs)
        except ValueError as exc:
            merge_rows.append({"id": rec["id"], "status": "REFUSED", "detail": str(exc)})
            continue
        rec["object_status"] = verdicts[0].status
        rec["object_merged_with"] = verdicts[0].merged_with
        merge_rows.append({"id": rec["id"], "status": "RECORDED",
                           "detail": f"{verdicts[0].status} merged_with={verdicts[0].merged_with}"})
        reg.add(rec["geometry_hash"], source="ycb", upstream_lineage=["YCB"],
                license=IY.YCB_LICENSE, derived_from=None, scale=1.0, name=rec["name"],
                n_vertices=rec["n_vertices"], descriptor=rec["descriptor"],
                collision_hash=rec["collision_hash"], mjcf_sha256=rec["mjcf_sha256"],
                visual_mesh_sha256=rec["visual_mesh_sha256"],
                upstream_archive_sha256=rec["upstream_archive_sha256"])
    reg.save()
    groups = {}
    for rec in rows:
        if rec["status"] == "ok":
            groups.setdefault(rec["geometry_hash"], []).append(rec["id"])
    duplicates = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    with (out / "identity_merge_v3.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "status", "detail"])
        w.writeheader()
        w.writerows(merge_rows)

    # ---- 2. draft release-002
    checks = []
    assets, holds = [], []
    for a in release1["assets"]:
        a = dict(a)
        a["tags"] = triage.get(a["id"], {}).get("tags", "")
        assets.append(a)
    for hold in release1["holds"]:
        holds.append(dict(hold))
    added = []
    decided = ({a["id"] for a in release1["assets"]}
               | {h["id"] for h in release1["holds"]})
    for oid in admitted:
        if oid in decided:
            # release-001 already ruled on this id (in or out); v3 re-triage must
            # not silently overturn that decision.
            continue
        info = by_body.get(f"ycb_{oid}")
        passed = bool(info and gate8["render_gate"][info["body"]]["passed"])
        tags = triage[oid]["tags"]
        if "ARTICULATED_CANDIDATE" in tags:
            holds.append({"id": oid, "reasons": ["ARTICULATED_CANDIDATE"],
                          "note": "带 ARTICULATED_CANDIDATE 标记，不作为刚体放行"})
            continue
        if not passed:
            holds.append({"id": oid, "reasons": ["GATE8_FAIL"],
                          "note": "门禁 8 未通过"})
            continue
        record = stamps_and_pass(registry, oid, checks, args.run_tag)
        record.update({"id": oid, "tags": tags,
                       "gate8": {"passed": passed,
                                 "mae_object": info["mae_object"],
                                 "cpu_std": info["cpu_std"],
                                 "object_fraction_segment": info.get("object_fraction_segment"),
                                 "camera_fill": info.get("camera_fill")}})
        assets.append(record)
        added.append(oid)

    draft = {
        "release": "ycb-release-002",
        "status": "DRAFT (H1b-3)",
        "signed_off": {},
        "gate_suite_current": {"version": GATE_SUITE_VERSION,
                               "sha256": GATE_SUITE_SEMANTIC_SHA256},
        "gates_verified": "1-8",
        "assets": sorted(assets, key=lambda a: a["id"]),
        "holds": sorted(holds, key=lambda h: h["id"]),
        "added_from": args.run_tag,
        "added": sorted(added),
        "identity": {"merged_ledger": str(merged),
                     "duplicate_groups": duplicates},
    }
    # verify EVERY asset in the draft, not only the newly added ones
    seen = {c["id"] for c in checks}
    for a in draft["assets"]:
        if a["id"] not in seen:
            stamps_and_pass(registry, a["id"], checks, a.get("source_run", args.run_tag))
    (out / "release.json").write_text(json.dumps(draft, indent=2, ensure_ascii=False))
    with (out / "release_checks_draft.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "gate", "passed", "stamp_ok", "reason"])
        w.writeheader()
        w.writerows(checks)
    print("assets:", len(draft["assets"]), "holds:", len(draft["holds"]))
    print("added:", added)
    print("duplicate groups:", duplicates)
    print("stamp rows:", len(checks),
          "all ok:", all(r["stamp_ok"] and r["passed"] for r in checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
