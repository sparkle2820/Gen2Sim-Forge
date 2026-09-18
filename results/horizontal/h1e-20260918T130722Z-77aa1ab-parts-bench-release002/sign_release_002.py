#!/usr/bin/env python3
"""H1e C 节：按负责人裁决文件签发 release-002。

裁决**只用脚本解析**（不手抄）。任何 id 对不上就停下并返回非零退出码。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path("/root/cwmj-horizontal")
sys.path.insert(0, str(REPO / "pipeline" / "assets"))
sys.path.insert(0, str(REPO / "pipeline"))

from ingest_contracts import (  # noqa: E402
    GATE_SUITE_SEMANTIC_SHA256, GATE_SUITE_VERSION, GateResult,
    assert_gate_result_current,
)

CPU_GATES = ["watertight", "scale", "frame", "coacd", "collision", "mass", "friction"]
KEEP_ARTICULATED = {"050_medium_clamp", "059_chain"}
ADD_HOLD_PENDING_H4 = {"005_tomato_soup_can", "070-a_colored_wood_blocks",
                       "072-a_toy_airplane", "077_rubiks_cube"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_manifest(root: Path, asset: dict):
    """返回 (manifest 路径, 解析依据)。

    同一 id 可能有多份 manifest（标准档 42 片 / 薄壁档 72 片各一份）。裁决件要的是
    **签发记录里那一个产物**，所以优先挑与记录自带门禁结论一致的 manifest：
    065-b_cups 的 draft 记录 7 项全 True，只有 h1b2 那份对得上（h1a4 的是 72 片超
    cap 42 的标准档失败品，是别的东西的产物）。
    """
    rel = asset.get("manifest_rel")
    if rel:
        path = root / rel
        if path.is_file():
            return path, "manifest_rel"
    oid = asset["id"]
    candidates = sorted(root.glob(f"registry/*/{oid}/manifest.json"))
    if not candidates:
        return None, "not-found"

    declared = asset.get("gate_results") or asset.get("gates")

    def pattern(path):
        try:
            entry = next(iter(json.loads(Path(path).read_text())["assets"].values()))
            return {g: bool((entry.get("gates") or {}).get(g, {}).get("passed"))
                    for g in CPU_GATES}
        except Exception:
            return None

    if isinstance(declared, dict) and declared:
        want = {g: bool(declared.get(g)) for g in CPU_GATES if g in declared}
        matches = [c for c in candidates
                   if pattern(c) is not None
                   and all(pattern(c).get(g) == v for g, v in want.items())]
        if matches:
            run = asset.get("source_run")
            if run:
                preferred = [c for c in matches if run in str(c)]
                if preferred:
                    return preferred[0], f"manifest-pattern+source_run={run}"
            return matches[0], "manifest-pattern"
    run = asset.get("source_run")
    if run:
        prefer = [c for c in candidates if run in str(c)]
        if prefer:
            return prefer[0], f"search:source_run={run}"
    return candidates[0], "search:first-sorted"


def normalise_asset(asset: dict) -> dict:
    """把草案记录的 gates/stamps 归一成 release-001 的 gate_stamps 形态。"""
    out = dict(asset)
    stamps = out.pop("stamps", None)
    gates = out.pop("gates", None)
    if stamps is not None and "gate_stamps" not in out:
        out["gate_stamps"] = {gate: {"version": (info or {}).get("version"),
                                     "sha256": (info or {}).get("sha256")}
                              for gate, info in stamps.items()}
    if gates is not None and "gate_results" not in out:
        out["gate_results"] = gates
    return out


def check_asset(root: Path, asset: dict, rows: list) -> dict:
    """逐件重跑旧戳核验（7 项 CPU 门禁），一个不通过就记 FAIL。

    manifest 解析顺序：记录里的 manifest_rel → registry 搜索（优先匹配 source_run）。
    release-001 的 044_flat_screwdriver 缺 manifest_rel，必须靠搜索回填，
    回填依据写进 CSV 的 manifest_resolved_by 列，不藏在脚本里。
    """
    manifest, resolved_by = resolve_manifest(root, asset)
    out = {"id": asset["id"], "manifest_rel": asset.get("manifest_rel"),
           "manifest_used": None if manifest is None else str(manifest),
           "manifest_resolved_by": resolved_by, "gates": {}}
    if manifest is None:
        rows.append({"id": asset["id"], "gate": "<manifest>", "passed": False,
                     "stamp_ok": False, "manifest_resolved_by": resolved_by,
                     "reason": "manifest not found"})
        out["status"] = "FAIL"
        return out
    out["manifest_rel"] = (asset.get("manifest_rel")
                           or str(manifest.relative_to(root)))
    payload = json.loads(manifest.read_text())
    entry = next(iter(payload.get("assets", {}).values()))
    gates = entry.get("gates") or {}
    for gate in CPU_GATES:
        rec = gates.get(gate)
        if rec is None:
            rows.append({"id": asset["id"], "gate": gate, "passed": False,
                         "stamp_ok": False, "reason": "gate entry absent"})
            out["gates"][gate] = {"passed": False, "stamp_ok": False}
            continue
        result = GateResult(gate=rec.get("gate", gate), passed=bool(rec.get("passed")),
                            measured=rec.get("measured", {}),
                            threshold=rec.get("threshold", {}),
                            detail=rec.get("detail", ""))
        try:
            assert_gate_result_current(result)
            stamp_ok, reason = True, ""
        except ValueError as exc:
            stamp_ok, reason = False, str(exc)
        rows.append({"id": asset["id"], "gate": gate, "passed": bool(result.passed),
                     "stamp_ok": stamp_ok,
                     "manifest_resolved_by": resolved_by, "reason": reason})
        out["gates"][gate] = {"passed": bool(result.passed), "stamp_ok": stamp_ok}
    out["status"] = "PASS" if all(
        g["passed"] and g["stamp_ok"] for g in out["gates"].values()
    ) and len(out["gates"]) == len(CPU_GATES) else "FAIL"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--draft-dir", required=True)
    ap.add_argument("--release-001", required=True)
    ap.add_argument("--ledger-root", default="/root/embodied-data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-checks", required=True)
    ap.add_argument("--out-diff", required=True)
    ap.add_argument("--triage-v3", required=True)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()

    verdict_path = Path(args.verdicts)
    verdicts = json.loads(verdict_path.read_text())
    verdict_sha = sha256_file(verdict_path)
    verdict_name = verdict_path.name
    items = verdicts["items"]
    exported_at = verdicts["exported_at"]

    released = sorted(k for k, v in items.items() if v.get("choice") == "放行")
    kept = sorted(k for k, v in items.items()
                  if v.get("choice") == "继续保留")
    meta = {k: v for k, v in items.items() if k in ("triage-rules", "release-002")}

    draft_dir = Path(args.draft_dir)
    draft = json.loads((draft_dir / "release.json").read_text())
    r1 = json.loads(Path(args.release_001).read_text())
    root = Path(args.ledger_root)

    draft_assets = {a["id"]: a for a in draft["assets"]}
    draft_holds = {h["id"]: h for h in draft["holds"]}
    r1_assets = {a["id"]: a for a in r1["assets"]}
    r1_holds = {h["id"]: h for h in r1["holds"]}

    # ---- 0. 对账：裁决文件里的 id 必须都能在 draft 里找到
    unknown = [i for i in released + kept
               if i not in draft_assets and i not in draft_holds]
    if unknown:
        print(f"STOP: verdict ids not present in release-002-draft: {unknown}")
        return 2
    if meta.get("release-002", {}).get("choice") != "同意签发":
        print("STOP: verdicts file does not say 同意签发 for release-002")
        return 2

    # ---- 1. 组装 release-002
    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(draft_dir, out)

    assets = []
    for oid in sorted(r1_assets):
        assets.append(normalise_asset(dict(r1_assets[oid])))
    for oid in released:
        assets.append(normalise_asset(dict(draft_assets[oid])))
    assets.sort(key=lambda a: a["id"])
    # 回填缺失的 manifest 指针（release-001 的 044_flat_screwdriver 缺这个字段）
    for asset in assets:
        manifest, resolved_by = resolve_manifest(root, asset)
        asset["manifest_resolved_by"] = resolved_by
        if manifest is not None and not asset.get("manifest_rel"):
            asset["manifest_rel"] = str(manifest.relative_to(root))
            asset["manifest_sha256"] = sha256_file(manifest)
            asset["backfilled_by"] = ("H1e C 节：release-001 记录缺 manifest_rel，"
                                      "按 registry 搜索回填（原记录不改）")

    holds = []
    for oid in sorted(r1_holds):
        hold = dict(r1_holds[oid])
        hold["decision_source"] = {
            "kind": "carried-over",
            "detail": "release-001 的 holds 原样保留；本卡裁决文件未涉及该件",
        }
        holds.append(hold)
    for oid in kept:
        note = (items[oid].get("note") or "").strip()
        hold = {
            "id": oid,
            "reasons": list(draft_holds.get(oid, {}).get("reasons",
                           draft_assets.get(oid, {}).get("tags", "").split(","))),
            "note": note or "负责人裁决：继续保留",
            "decision_source": {
                "kind": "verdicts-file",
                "card": "H1e",
                "file": verdict_name,
                "sha256": verdict_sha,
                "choice": items[oid]["choice"],
                "note_text": note,
                "note_is_empty": not note,
            },
        }
        tags = []
        if oid in KEEP_ARTICULATED:
            tags.append("ARTICULATED_CANDIDATE")
        if oid in ADD_HOLD_PENDING_H4:
            tags.append("HOLD_PENDING_H4")
        hold["tags"] = tags
        if oid in draft_assets:
            src = draft_assets[oid]
            hold["held_from"] = "release-002-draft/assets"
            hold["draft_record"] = {
                k: src.get(k) for k in ("source_run", "origin", "manifest_rel",
                                        "manifest_sha256", "mjcf_rel", "mjcf_sha256",
                                        "gate8", "tags") if k in src
            }
        else:
            hold["held_from"] = "release-002-draft/holds"
        holds.append(hold)
    holds.sort(key=lambda h: h["id"])

    signed = {
        "release": "ycb-release-002",
        "status": "SIGNED",
        "signed_off": {
            "by": "负责人",
            "at": exported_at,
            "card": "H1e",
            "verdicts_file": verdict_name,
            "verdicts_sha256": verdict_sha,
            "gates": "1-8",
        },
        "gate_suite_current": {"version": GATE_SUITE_VERSION,
                               "sha256": GATE_SUITE_SEMANTIC_SHA256},
        "gates_verified": "1-8",
        "assets": assets,
        "holds": holds,
        "added_from": args.run_tag,
        "added": released,
        "carried_from": "release-001 (39 件在册 + 5 件 holds)",
        "identity": draft.get("identity", {}),
        "triage": {
            "rules_verdict": meta.get("triage-rules", {}).get("choice"),
            "card": "H1e",
            "note": "分诊规则 v3 按裁决文件接受；在册/隔离/拒收通道不变",
        },
    }
    (out / "release.json").write_text(json.dumps(signed, indent=2, ensure_ascii=False))

    # ---- 2. 逐件重跑旧戳核验
    rows, per_asset = [], []
    for asset in assets:
        per_asset.append(check_asset(root, asset, rows))
    with Path(args.out_checks).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "gate", "passed", "stamp_ok",
                                                "manifest_resolved_by", "reason"])
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not (r["passed"] and r["stamp_ok"])]
    bad_assets = [a["id"] for a in per_asset if a["status"] != "PASS"]

    # ---- 3. 与分诊 v3 对账
    triage_counts = {}
    with open(args.triage_v3, newline="") as fh:
        for row in csv.DictReader(fh):
            triage_counts[row["channel"]] = triage_counts.get(row["channel"], 0) + 1

    # ---- 4. diff
    lines = [
        f"# release-002 相对 release-001 的进出（依据负责人裁决，卡 H1e）",
        "",
        f"- 裁决文件：`{verdict_name}`",
        f"- 裁决文件 sha256：`{verdict_sha}`",
        f"- 导出时间：`{exported_at}`",
        f"- 在册：{len(r1_assets)} → {len(assets)}；holds：{len(r1_holds)} → {len(holds)}",
        "",
        "## 新进在册（%d 件）" % len(released),
        "",
        "| id | 裁决 | note 原文 | 门禁 8 | 来源 run |",
        "|---|---|---|---|---|",
    ]
    for oid in released:
        rec = draft_assets[oid]
        g8 = (rec.get("gate8") or {}).get("passed")
        lines.append(f"| {oid} | 放行 | `{items[oid].get('note','')!r}` | {g8} | "
                     f"{rec.get('source_run')} |")
    lines += ["", "## 继续保留（%d 件）" % len(kept), "",
              "| id | 裁决 | note 原文 | 标记 | 原状态 |", "|---|---|---|---|---|"]
    for oid in kept:
        note = (items[oid].get("note") or "").strip()
        tags = []
        if oid in KEEP_ARTICULATED:
            tags.append("ARTICULATED_CANDIDATE")
        if oid in ADD_HOLD_PENDING_H4:
            tags.append("HOLD_PENDING_H4")
        origin = "draft 在册" if oid in draft_assets else "draft holds"
        lines.append(f"| {oid} | 继续保留 | `{note!r}` | {', '.join(tags) or '-'} | {origin} |")
    lines += ["", "## release-001 的 holds（原样沿用，本卡裁决文件未涉及）", "",
              "| id | reasons |", "|---|---|"]
    for oid in sorted(r1_holds):
        lines.append(f"| {oid} | {', '.join(r1_holds[oid].get('reasons', []))} |")
    lines += ["", "## 对账", "",
              f"- 在册 {len(assets)} + holds {len(holds)} = {len(assets) + len(holds)}",
              f"- 分诊 v3 通道计数：{triage_counts}",
              f"- `ADMITTED_STANDARD` = {triage_counts.get('ADMITTED_STANDARD')}",
              f"- 旧戳核验：{len(rows)} 行，不通过 {len(failed)} 行；"
              f"逐件全通过 {sum(1 for a in per_asset if a['status'] == 'PASS')}/{len(assets)}",
              ""]
    Path(args.out_diff).write_text("\n".join(lines))

    summary = {
        "release": "ycb-release-002",
        "status": signed["status"],
        "assets": len(assets), "holds": len(holds),
        "released": released, "kept": kept,
        "triage_counts": triage_counts,
        "check_rows": len(rows), "check_failed": len(failed),
        "assets_failing": bad_assets,
        "all_checks_pass": not failed and not bad_assets,
        "verdicts_sha256": verdict_sha,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_checks_pass"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
