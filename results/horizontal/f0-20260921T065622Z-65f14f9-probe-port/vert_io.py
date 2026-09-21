"""F0：从横向仓库的产物里取出 harness 需要的东西。

`grasp_harness.inertial_from_mjcf()` 读的是 W6 批次写进 MJCF 的 `<inertial>`，
而横向的资产 MJCF 没有这个元素（质量写在每个 geom 的 `density` 上），
所以这里用 MuJoCo 自己编译出来的 `body_mass` / `body_ipos` / `body_inertia`
作为同一个"包记录值"的等价来源，并把来源与口径写进结果。
"""
from __future__ import annotations

import glob
from pathlib import Path

import mujoco
import numpy as np
import trimesh


def object_body_id(model, body_name=None):
    if body_name:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0:
            return bid
    for b in range(1, model.nbody):
        if int(model.body_parentid[b]) == 0:
            return b
    raise RuntimeError("no object body")


def inertial_from_mjcf(mjcf_path, body_name=None) -> dict:
    """包记录值：质量 / 质心 / 惯量，取自 MuJoCo 对该 MJCF 的编译结果。"""
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    bid = object_body_id(model, body_name)
    return {
        "verdict": "PASS",
        "com": [float(v) for v in model.body_ipos[bid]],
        "mass_kg": float(model.body_mass[bid]),
        "inertia_diag": [float(v) for v in model.body_inertia[bid]],
        "inertia_frame": "diaginertia（MuJoCo 由 geom density 编译所得）",
        "source": str(mjcf_path),
        "reason": "",
    }


def asset_paths(derived_root, run, asset, tier=None):
    """返回 (visual_obj, [hull_obj...], mjcf, world_xml)。tier 形如 'complex'/'thin'。"""
    base = Path(derived_root) / run
    sub = base / tier if tier else base
    mjcf_dir = sub / "mjcf" / asset
    mjcf = sorted(mjcf_dir.glob("*.xml"))
    obj = sorted(glob.glob(str(base / "extracted" / asset / "*" / "google_16k" / "textured.obj")))
    if not obj:
        obj = sorted(glob.glob(str(base / "extracted" / asset / "*" / "*" / "textured.obj")))
    hulls = sorted(glob.glob(str(base / "coacd" / asset / "*" / "assets" / "*" / "part_*.obj")))
    if not hulls:
        hulls = sorted(glob.glob(str(sub / "coacd" / asset / "*" / "assets" / "*" / "part_*.obj")))
    world = [p for p in mjcf if p.name.endswith("_world.xml")]
    objxml = [p for p in mjcf if not p.name.endswith("_world.xml") and not p.name.endswith("_incl.xml")]
    return {
        "visual": obj[0] if obj else None,
        "hulls": hulls,
        "mjcf": str(objxml[0]) if objxml else None,
        "world_xml": str(world[0]) if world else None,
    }


def load_visual(path):
    return trimesh.load(str(path), force="mesh")
