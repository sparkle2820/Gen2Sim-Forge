#!/usr/bin/env python3
"""Stage1 A: package the run dir into the deliverable contract.

- ``source_inventory.json``: every source file consumed, with sha256, plus the
  canonical outputs and identity-bridge verdicts.
- ``source_archive_refs.json``: the read-only archive statement (originals are
  referenced in place, never rewritten).
- depth compaction: camera-z float32 .npy -> float16 and removal of the raw
  buffer copies (f16 ulp at 0.25 m is ~0.0001 m, two orders below the 2 mm
  depth gate; the conversion is recorded per file).
- ``contact_sheet.png``: per asset x condition sample tiles.
- ``manifests.sha256``: one line per delivered file (bulk included).
- ``README.md``: the exact reproducible commands.
- ``decision.md``: A-stage status and the B-pilot handoff entry point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCHEMA = "stage1a_package_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_depth(run_dir: Path) -> dict:
    """camera-z f32 -> f16, drop raw buffers; returns the conversion record."""
    record = {"converted": 0, "dropped_raw": 0, "max_abs_error_f16": 0.0}
    patterns = ("conditioning/*/*/depth/*.npy", "controls/*/*/depth/*.npy")
    seen = set()
    for pattern in patterns:
        for npy in sorted(run_dir.glob(pattern)):
            if npy in seen:
                continue
            seen.add(npy)
            if npy.name.endswith("_raw.npy"):
                npy.unlink()
                record["dropped_raw"] += 1
                continue
            arr = np.load(npy)
            f16 = arr.astype(np.float16)
            err = float(np.abs(f16.astype(np.float32) - arr).max())
            record["max_abs_error_f16"] = max(record["max_abs_error_f16"], err)
            np.save(npy, f16)
            record["converted"] += 1
    record["note"] = "camera-z float32->float16; max_abs_error_f16 in metres across all converted files"
    return record


def build_source_inventory(run_dir: Path, inventory_path: Path) -> dict:
    planning = json.loads(inventory_path.read_text(encoding="utf-8"))
    report = json.loads((run_dir / "import_report.json").read_text(encoding="utf-8"))
    by_id = {r["asset_id"]: r for r in report["assets"]}
    assets = {}
    for entry in planning["assets"]:
        aid = entry["id"]
        if aid not in by_id:
            continue
        r = by_id[aid]
        prov = json.loads(
            (run_dir / "canonical_asset" / aid / "provenance.json").read_text(encoding="utf-8")
        )
        sources = {
            "source_obj": entry["mesh_path"],
            "mjcf_used": r["mjcf_used"],
        }
        if entry.get("texture_path"):
            sources["texture"] = entry["texture_path"]
        if entry.get("license_path"):
            sources["license"] = entry["license_path"]
        assets[aid] = {
            "candidate_id": entry["candidate_id"],
            "source_family": entry["source_family"],
            "source_files": {
                k: {"path": v, "sha256": sha256_file(Path(v))} for k, v in sources.items()
            },
            "candidate_geometry_hash": entry["candidate_geometry_hash"],
            "hash_scope": entry.get("hash_scope", "source_mesh_not_physics_release"),
            "canonical": {
                "obj": r["canonical_obj"],
                "vertex_count": r["vertex_count"],
                "face_count": r["face_count"],
                "has_texcoords": r["has_texcoords"],
                "bbox_diag_m": r["bbox_diag_m"],
                "geometry_hash": r["canonical_geometry_hash"],
                "physics_snapshot_sha256": r["physics_snapshot_sha256"],
                "identity_bridge": prov["identity_bridge"],
                "identity_bridge_diagnosis": prov.get("identity_bridge_diagnosis"),
            },
            "license": entry.get("source_asset_license"),
            "admission_status": "RESEARCH_CANDIDATE_NOT_REGISTERED",
        }
    return {
        "schema": SCHEMA,
        "planning_inventory": str(inventory_path),
        "planning_status": planning["status"],
        "assets": assets,
        "note": (
            "candidate-sidecar records only; no AppearanceAssetManifest is created "
            "because licence fields remain UNDECLARED for LIBERO sources (plan sec. 8)"
        ),
    }


def build_archive_refs(run_dir: Path, inventory_path: Path) -> dict:
    planning = json.loads(inventory_path.read_text(encoding="utf-8"))
    refs = []
    for entry in planning["assets"]:
        for key in ("mesh_path", "mjcf_path", "texture_path", "license_path"):
            if entry.get(key):
                refs.append(
                    {"asset_id": entry["id"], "role": key, "path": entry[key],
                     "sha256": sha256_file(Path(entry[key])), "touched": False}
                )
    return {
        "schema": "stage1a_source_archive_refs_v1",
        "statement": "all source files referenced read-only in place; never rewritten",
        "refs": refs,
    }


def build_contact_sheet(run_dir: Path) -> Path:
    conditions = {
        "A01": ["orig", "gref", "coll"],
        "A04": ["orig", "gref", "coll"],
        "A06": ["orig", "gref", "coll", "proctruth"],
    }
    # one mid-ring train camera + one closeup test camera per asset
    picks = {"A01": ["cam006", "cam105"], "A04": ["cam006", "cam105"], "A06": ["cam006", "cam105"]}
    tile = 256
    rows = []
    for aid, conds in conditions.items():
        for cond_name in conds:
            row = []
            for cam in picks[aid]:
                p = run_dir / "conditioning" / aid / cond_name / "rgb" / f"{cam}.png"
                if p.exists():
                    row.append((f"{aid}/{cond_name}", Image.open(p).resize((tile, tile))))
            rows.append(row)
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGB", (cols * tile, len(rows) * (tile + 18)), (15, 15, 15))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        for j, (label, img) in enumerate(row):
            sheet.paste(img, (j * tile, i * (tile + 18) + 18))
            draw.text((j * tile + 4, i * (tile + 18) + 2), label, fill=(230, 230, 230))
    out = run_dir / "contact_sheet.png"
    sheet.save(out)
    return out


def write_manifests(run_dir: Path) -> Path:
    lines = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(run_dir)}")
    out = run_dir / "manifests.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_readme(run_dir: Path, inventory_path: Path, depth_record: dict) -> None:
    cmds = f"""# Stage1 A — 资产导入与非生成正控（run_dir）

执行日期见 decision.md。三个样本：A01 cream_cheese、A04 porcelain_mug、A06 basic_popup_toaster。

## 可重复命令（在 repo 的 pipeline/appearance/ 下）

```bash
PY=<openvla-oft python>
INV={inventory_path}
RUN={run_dir}

# 1) 导入：MJCF 编译 -> 米制 body-local canonical mesh + 物理快照 + 语义约束
$PY stage1a_asset_import.py   --inventory $INV --run-dir $RUN --assets A01,A04,A06
# 2) 相机清单（确定性，无 RNG；train 72 / dev 12 / test 32 @512px fovy45）
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A01/provenance.json --out-dir $RUN
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A04/provenance.json --out-dir $RUN
$PY stage1a_camera_plan.py    --provenance $RUN/canonical_asset/A06/provenance.json --out-dir $RUN
# 3) 条件渲染：orig / gref / coll (+ A06 proctruth)；RGB + camera-z 深度 + 精确分割掩码
$PY stage1a_conditioning.py   --run-dir $RUN --assets A01,A04,A06
# 4) 正负控 + gates 冻结（在看到任何生成结果之前）
$PY stage1a_controls.py       --run-dir $RUN --assets A01,A04,A06
# 5) 打包（本步）：source_inventory / archive_refs / 联系表 / manifests
$PY stage1a_package.py        --run-dir $RUN --inventory $INV
# 6) A_GS（GPU 机，appearance 环境）：
$PY stage1a_gs_r0.py          --run-dir $RUN --asset A01 --iters 2000
```

## 关键约定

- 相机：MuJoCo/OpenGL c2w（+X 右、+Y 上、-Z 视向），K 由 fovy=45° 推出；清单含
  逐相机 look-at 重投影断言（目标必须落在像主点，容差 0.5px）。
- 深度：**camera-z 米**，float16（打包时从 f32 压缩，全量最大量化误差
  {depth_record['max_abs_error_f16']:.2e} m），0 = 未命中（背景用精确分割清零）。
- 掩码：MuJoCo 分割缓冲的 geom id，非颜色阈值。
- gates.json 在任何生成输出存在之前冻结；阈值与负控证据见该文件 calibration 段。
"""
    (run_dir / "README.md").write_text(cmds, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--inventory", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    inventory_path = Path(args.inventory)

    depth_record = compact_depth(run_dir)
    (run_dir / "depth_compaction_record.json").write_text(
        json.dumps(depth_record, indent=2), encoding="utf-8"
    )
    inv = build_source_inventory(run_dir, inventory_path)
    (run_dir / "source_inventory.json").write_text(
        json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    refs = build_archive_refs(run_dir, inventory_path)
    (run_dir / "source_archive_refs.json").write_text(
        json.dumps(refs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    sheet = build_contact_sheet(run_dir)
    write_readme(run_dir, inventory_path, depth_record)
    manifest = write_manifests(run_dir)
    print(f"packaged: {len(inv['assets'])} assets, contact sheet {sheet.name}, "
          f"{len(manifest.read_text().splitlines())} files hashed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
