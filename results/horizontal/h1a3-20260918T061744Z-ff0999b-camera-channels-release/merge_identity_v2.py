#!/usr/bin/env python3
"""H1a-3 F1: re-merge the 85 H1b-2 ledgers, this time confirming aliases.

Same replay as H1a-2's `merge_identity.py`, with one addition: ids listed in
`--alias <id>=<canonical-id>` are recorded with an explicit
`object_id_alias_of`, which is the only thing that gets a repeated geometry past
the ledger's fail-closed door.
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
    """Read one row per asset out of the per-asset H1b-2 registries (read-only)."""
    rows = []
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        rec = {"id": d.name, "status": "ok", "geometry_hash": None,
               "name": None, "n_vertices": None, "descriptor": None,
               "error": "", "merge_status": "", "refusal": ""}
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-registry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alias", action="append", default=[],
                    help="<id>=<canonical-id>, repeatable")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    aliases = {}
    for spec in args.alias:
        oid, target = spec.split("=", 1)
        aliases[oid] = target

    src = Path(args.source_registry)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = collect(src)
    registry_path = out / "registry.json"
    registry = AR.AssetRegistry(str(registry_path))
    ledger = AR.IdentityLedger(AR.identity_ledger_path(str(registry_path), None))

    recorded_alias = {}
    for rec in rows:
        if rec["status"] != "ok":
            continue
        kwargs = {}
        target = aliases.get(rec["id"])
        if target:
            kwargs["object_id_alias_of"] = target
        try:
            verdicts = AR.record_ingested_asset_identity(
                ledger, record_prefix=f"ycb:{rec['id']}", source="ycb",
                benchmark="YCB", upstream_lineage=["YCB"],
                geometry_hash=rec["geometry_hash"],
                collision_hash=rec["collision_hash"],
                object_id_namespace="YCB", canonical_object_id=rec["id"],
                source_object_id=rec["id"], **kwargs)
        except ValueError as exc:
            rec["merge_status"] = "REFUSED"
            rec["refusal"] = str(exc)
            continue
        rec["merge_status"] = "RECORDED"
        rec["family_key"] = verdicts[0].family_key
        rec["object_status"] = verdicts[0].status
        rec["object_merged_with"] = verdicts[0].merged_with
        if target:
            recorded_alias[rec["id"]] = target
        registry.add(rec["geometry_hash"], source="ycb", upstream_lineage=["YCB"],
                     license=IY.YCB_LICENSE, derived_from=None, scale=1.0,
                     name=rec["name"], n_vertices=rec["n_vertices"],
                     descriptor=rec["descriptor"],
                     collision_hash=rec["collision_hash"],
                     mjcf_sha256=rec["mjcf_sha256"],
                     visual_mesh_sha256=rec["visual_mesh_sha256"],
                     upstream_archive_sha256=rec["upstream_archive_sha256"])
    registry.save()

    columns = ["id", "status", "merge_status", "geometry_hash", "collision_hash",
               "visual_mesh_sha256", "mjcf_sha256", "upstream_archive_sha256",
               "object_status", "object_merged_with", "family_key", "refusal"]
    with (out / "identity_merge_v2.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for rec in rows:
            w.writerow({c: rec.get(c, "") for c in columns})

    alias_payload = {
        "canonical": {k: v for k, v in recorded_alias.items()},
        "note": "037-a_scissors is the kept identity; 037_scissors is the same "
                "geometry recorded as an alias (负责人 2026-09-18 裁决).",
        "family_key": next((r.get("family_key") for r in rows
                            if r["id"] == "037-a_scissors"), None),
        "aliases_in_ledger": [
            {"id": r["id"], "alias_of": recorded_alias.get(r["id"])}
            for r in rows if r["id"] in recorded_alias],
    }
    (out / "aliases.json").write_text(json.dumps(alias_payload, indent=2,
                                                 ensure_ascii=False))
    refused = [r["id"] for r in rows if r.get("merge_status") == "REFUSED"]
    print("items=%d recorded=%d refused=%s aliases=%s" % (
        len(rows), sum(1 for r in rows if r.get("merge_status") == "RECORDED"),
        refused, recorded_alias))
    for rec in rows:
        if rec["id"].startswith("037"):
            print("  %-18s %-9s object=%s merged_with=%s" % (
                rec["id"], rec.get("merge_status"), rec.get("object_status"),
                rec.get("object_merged_with")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
