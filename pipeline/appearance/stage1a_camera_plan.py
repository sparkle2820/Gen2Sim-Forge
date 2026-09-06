#!/usr/bin/env python3
"""Stage1 A: deterministic object-frame camera lists (train/dev/test).

Cameras orbit the canonical asset's body-local bounding box.  Every camera is
a MuJoCo/OpenGL pose (+X right, +Y up, view along -Z) stored as c2w plus the
pinhole intrinsics implied by a fixed vertical FOV -- the same convention the
S0 adapter (``appearance_gsplat_adapter``) consumes via ``CameraSpec``.

The lists are generated from trigonometry only: no RNG, no per-run state, so
the same command re-creates byte-identical files.  ``gates.json`` freezing in
``stage1a_controls`` relies on that.

Split design (execution-plan section 6): 72 train = 3 polar rings x 24
azimuths; 12 dev at offset heights/radii; 24 locked test on unseen azimuths
plus close-range views.  Held-out angles avoid reusing neighbouring train
frames as "novel" views.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SCHEMA = "stage1a_camera_plan_v1"
CONVENTION = "mujoco_opengl_c2w"  # +X right, +Y up, forward = -Z; matches CameraSpec
WIDTH = HEIGHT = 512
FOVY_DEG = 45.0
NEAR_M = 0.005
FAR_M = 10.0
WORLD_UP = np.array([0.0, 0.0, 1.0])

TRAIN_RING_POLARS_DEG = (35.0, 60.0, 85.0)
TRAIN_AZIMUTH_COUNT = 24
# Dev: same ring radii, azimuths offset by half a step, plus top-down/bottom-up.
DEV_COUNT = 12
# Test: unseen azimuths (7.5 deg offset from train grid), one high/one low
# polar, and close-range views at reduced radius.  Frozen list, never trained on.
TEST_UNSEEN_COUNT = 16
TEST_CLOSEUP_COUNT = 8

DIST_FACTOR = 2.4  # orbit radius = factor * bbox diagonal


def look_at_c2w(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo/OpenGL camera-to-world looking from eye at target.

    c2w rotation columns are the camera axes in world coords: +X right,
    +Y up, -Z view direction.  Column stacking (not row assignment) is what
    makes the -Z column the view direction; the reprojection assertion in
    ``stage1a_conditioning`` fails loudly if this ever drifts again.
    """
    forward = target - eye
    norm = np.linalg.norm(forward)
    if norm <= 0:
        raise ValueError("eye == target")
    forward = forward / norm
    right = np.cross(forward, WORLD_UP)
    rnorm = np.linalg.norm(right)
    if rnorm < 1e-9:  # looking straight up/down: pick a fixed horizontal axis
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / rnorm
    up = np.cross(right, forward)
    c2w = np.eye(4)
    c2w[:3, :3] = np.column_stack([right, up, -forward])
    c2w[:3, 3] = eye
    return c2w


def _camera_entry(index: int, split: str, c2w: np.ndarray, radius: float, tag: str) -> dict:
    return {
        "camera_index": index,
        "split": split,
        "tag": tag,
        "width": WIDTH,
        "height": HEIGHT,
        "vertical_fov_degrees": FOVY_DEG,
        "near_m": NEAR_M,
        "far_m": FAR_M,
        "camera_convention": CONVENTION,
        "raster_convention": "top_left_hwc_uint8",
        "T_world_camera": [[float(v) for v in row] for row in c2w],
        "orbit_radius_m": float(radius),
        "focal_px": float(0.5 * HEIGHT / math.tan(math.radians(FOVY_DEG) * 0.5)),
    }


def _rings(center: np.ndarray, diag: float, polars, azimuths, radius: float, split, start_index, tag_prefix):
    entries = []
    for polar in polars:
        for az in azimuths:
            pr, azr = math.radians(polar), math.radians(az)
            eye = center + radius * np.array(
                [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)]
            )
            entries.append(
                _camera_entry(start_index + len(entries), split, look_at_c2w(eye, center), radius,
                              f"{tag_prefix}_polar{polar:g}_az{az:g}")
            )
    return entries


def build_camera_plan(bbox_min: np.ndarray, bbox_max: np.ndarray) -> dict:
    center = 0.5 * (bbox_min + bbox_max)
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    radius = DIST_FACTOR * diag
    close_radius = 0.55 * radius

    train = _rings(
        center, diag, TRAIN_RING_POLARS_DEG,
        [360.0 * k / TRAIN_AZIMUTH_COUNT for k in range(TRAIN_AZIMUTH_COUNT)],
        radius, "train", 0, "train",
    )
    # Dev: half-step azimuth offset, two radii, plus nadir/nadir-opposite views.
    dev = []
    dev_az = [360.0 * (k + 0.5) / TRAIN_AZIMUTH_COUNT for k in range(5)]
    dev += _rings(center, diag, (47.5,), dev_az[:5], radius * 1.12, "dev", len(train), "dev_highbias")
    dev += _rings(center, diag, (72.5,), dev_az[:3], radius * 0.9, "dev", len(train) + 5, "dev_lowbias")
    for k, (polar, az) in enumerate([(4.0, 15.0), (176.0, 195.0), (4.0, 205.0), (176.0, 30.0)]):
        pr, azr = math.radians(polar), math.radians(az)
        eye = center + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)]
        )
        dev.append(_camera_entry(len(train) + 8 + k, "dev", look_at_c2w(eye, center), radius, f"dev_pole_polar{polar:g}"))

    # Test: azimuths between train samples (7.5 deg offset), unseen polars, close-ups.
    test = []
    az_offset = 180.0 / TRAIN_AZIMUTH_COUNT  # 7.5 deg
    test_az = [360.0 * k / TRAIN_AZIMUTH_COUNT + az_offset for k in range(TEST_UNSEEN_COUNT // 2)]
    test += _rings(center, diag, (42.5, 77.5), test_az, radius, "test", 0, "test_unseen")
    test += _rings(center, diag, (25.0,), test_az[:4], radius, "test", 0, "test_high")
    test += _rings(center, diag, (95.0,), test_az[:4], radius, "test", 0, "test_low")
    close_az = [360.0 * k / TEST_CLOSEUP_COUNT + az_offset for k in range(TEST_CLOSEUP_COUNT)]
    test += _rings(center, diag, (60.0,), close_az, close_radius, "test", 0, "test_closeup")
    for offset, entry in enumerate(test):
        entry["camera_index"] = len(train) + len(dev) + offset

    plan = {
        "schema": SCHEMA,
        "convention": CONVENTION,
        "width": WIDTH,
        "height": HEIGHT,
        "fovy_degrees": FOVY_DEG,
        "near_m": NEAR_M,
        "far_m": FAR_M,
        "bbox_min_m": [float(v) for v in bbox_min],
        "bbox_max_m": [float(v) for v in bbox_max],
        "bbox_center_m": [float(v) for v in center],
        "bbox_diag_m": diag,
        "orbit_radius_m": radius,
        "closeup_radius_m": close_radius,
        "counts": {"train": len(train), "dev": len(dev), "test": len(test)},
        "cameras": train + dev + test,
    }
    plan["content_sha256"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, help="canonical_asset/<AID>/provenance.json")
    parser.add_argument("--out-dir", required=True, help="run_dir to write camera_train/dev/test.json")
    args = parser.parse_args()

    prov = json.loads(Path(args.provenance).read_text(encoding="utf-8"))
    bbox_min = np.array(prov["bbox_min_m"])
    bbox_max = np.array(prov["bbox_max_m"])
    plan = build_camera_plan(bbox_min, bbox_max)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        cameras = [c for c in plan["cameras"] if c["split"] == split]
        payload = {
            "schema": SCHEMA,
            "asset_id": prov["asset_id"],
            "split": split,
            "plan_content_sha256": plan["content_sha256"],
            "count": len(cameras),
            "convention": CONVENTION,
            "cameras": cameras,
        }
        payload["content_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        # per-asset file name: one run_dir carries three assets
        (out_dir / f"camera_{split}_{prov['asset_id']}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"{prov['asset_id']} {split}: {len(cameras)} cameras -> "
            f"camera_{split}_{prov['asset_id']}.json"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
