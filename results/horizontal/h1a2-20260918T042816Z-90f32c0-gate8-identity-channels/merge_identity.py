#!/usr/bin/env python3
"""H1a-2 C: replay the 85 per-asset H1b-2 ledgers into ONE ledger, then look
for duplicate geometry groups.

Read-only on the H1b-2 inputs: nothing under the source registry directory is
opened for writing; the merged registry and ledger are new files in a new
directory.
"""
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

FIELDS = ("collision_hash", "visual_mesh_sha256", "mjcf_sha256",
          "upstream_archive_sha256")


def collect(src: Path) -> list:
    rows = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        rec = {"id": d.name, "status": "ok", "geometry_hash": None,
               "manifest_geometry_hash": None, "name": None, "n_vertices": None,
               "descriptor": None, "error": "", "merge_status": "",
               "refusal": ""}
        for f in FIELDS:
            rec[f] = None
        try:
            reg = json.loads((d / "registry.json").read_text())
            key, entry = next(iter(reg.items()))
            rec["geometry_hash"] = key
            rec["name"] = entry.get("name")
            rec["n_vertices"] = entry.get("n_vertices")
            rec["descriptor"] = entry.get("descriptor")
            for f in FIELDS:
                rec[f] = entry.get(f)
            man = json.loads((d / "manifest.json").read_text())
            asset = next(iter(man.get("assets", {}).values()))
            rec["manifest_geometry_hash"] = asset.get("geometry_hash")
        except Exception as exc:                                    # noqa: BLE001
            rec["status"] = "INCOMPLETE"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-registry", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.source_registry)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = collect(src)
    merged_registry_path = out / "registry.json"
    registry = AR.AssetRegistry(str(merged_registry_path))
    ledger = AR.IdentityLedger(
        AR.identity_ledger_path(str(merged_registry_path), None))

    for rec in rows:
        if rec["status"] != "ok":
            continue
        rec["verdicts"] = []
        try:
            verdicts = AR.record_ingested_asset_identity(
                ledger,
                record_prefix=f"ycb:{rec['id']}",
                source="ycb",
                benchmark="YCB",
                upstream_lineage=["YCB"],
                geometry_hash=rec["geometry_hash"],
                collision_hash=rec["collision_hash"],
                object_id_namespace="YCB",
                canonical_object_id=rec["id"],
                source_object_id=rec["id"],
            )
        except ValueError as exc:
            # The ledger is FAIL-CLOSED on a repeated geometry: it refuses the
            # second canonical id unless an alias is confirmed explicitly. That
            # refusal IS the dedup verdict this section is looking for, so it is
            # recorded and the remaining assets keep merging.
            rec["merge_status"] = "REFUSED"
            rec["refusal"] = str(exc)
            rec["object_status"] = "REFUSED"
            rec["object_merged_with"] = ""
            continue
        rec["merge_status"] = "RECORDED"
        for verdict in verdicts:
            kind = verdict.record_id.rsplit(":", 1)[-1]
            rec[f"{kind}_status"] = verdict.status
            rec[f"{kind}_merged_with"] = verdict.merged_with
            rec[f"{kind}_family_key"] = verdict.family_key
            rec["verdicts"].append({"record_id": verdict.record_id,
                                    "status": verdict.status,
                                    "family_key": verdict.family_key,
                                    "merged_with": verdict.merged_with,
                                    "reason": verdict.reason})
        if rec["merge_status"] != "RECORDED":
            continue
        registry.add(
            rec["geometry_hash"], source="ycb", upstream_lineage=["YCB"],
            license=IY.YCB_LICENSE, derived_from=None, scale=1.0,
            name=rec["name"], n_vertices=rec["n_vertices"],
            descriptor=rec["descriptor"],
            collision_hash=rec["collision_hash"],
            mjcf_sha256=rec["mjcf_sha256"],
            visual_mesh_sha256=rec["visual_mesh_sha256"],
            upstream_archive_sha256=rec["upstream_archive_sha256"])
    registry.save()

    groups = {}
    for rec in rows:
        if rec["status"] == "ok":
            groups.setdefault(rec["geometry_hash"], []).append(rec)
    duplicate_groups = []
    for gh, members in sorted(groups.items()):
        if len(members) < 2:
            continue

        def same(field):
            values = {m[field] for m in members}
            return len(values) == 1

        duplicate_groups.append({
            "geometry_hash": gh,
            "ids": [m["id"] for m in members],
            "visual_mesh_sha256_same": same("visual_mesh_sha256"),
            "collision_hash_same": same("collision_hash"),
            "mjcf_sha256_same": same("mjcf_sha256"),
            "upstream_archive_sha256_same": same("upstream_archive_sha256"),
            "members": [{k: m[k] for k in ("id",) + FIELDS} for m in members],
        })

    columns = ["id", "status", "error", "merge_status", "geometry_hash",
               "manifest_geometry_hash", "collision_hash", "visual_mesh_sha256",
               "mjcf_sha256", "upstream_archive_sha256", "object_status",
               "object_merged_with", "collision_status", "collision_merged_with",
               "coacd_status", "coacd_merged_with", "refusal"]
    with (out / "identity_merge.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for rec in rows:
            w.writerow({c: rec.get(c, "") for c in columns})
    (out / "duplicate_groups.json").write_text(
        json.dumps(duplicate_groups, indent=2, ensure_ascii=False))

    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"items={len(rows)} merged={ok} incomplete={len(rows) - ok} "
          f"duplicate_groups={len(duplicate_groups)}")
    for g in duplicate_groups:
        print("  group", g["geometry_hash"], g["ids"],
              "visual_same=", g["visual_mesh_sha256_same"],
              "collision_same=", g["collision_hash_same"],
              "mjcf_same=", g["mjcf_sha256_same"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
