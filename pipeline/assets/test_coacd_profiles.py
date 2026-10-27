#!/usr/bin/env python3
"""H1a-2 G1: the producer profiles, with `standard` pinned byte-for-byte."""
from __future__ import annotations

import os
import pathlib
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import ingest_ycb as IY

# The literal list this importer produced before the profile switch existed.
FROZEN_STANDARD_005 = [
    "--threshold", "0.05", "--max-convex-hull", "42",
    "--mcts-max-depth", "5", "--mcts-nodes", "40",
    "--mcts-iterations", "250", "--pca", "--seed", "0",
    "--repair-numerical-convexity",
]


def test_standard_is_byte_identical_to_the_frozen_list():
    assert IY.coacd_args_for(0.05) == FROZEN_STANDARD_005
    assert IY.coacd_args_for(0.05, "standard") == FROZEN_STANDARD_005


def test_standard_ladder_is_unchanged():
    assert IY.COACD_PROFILES["standard"]["ladder"] == IY.COACD_THRESHOLD_LADDER
    assert IY.COACD_PROFILES["standard"]["max_convex_hull"] == 42
    assert IY.COACD_PROFILES["standard"]["real_metric"] is False


def test_thin_wall_profile_changes_only_threshold_and_cap():
    args = IY.coacd_args_for(0.01, "thin_wall")
    assert args[:4] == ["--threshold", "0.01", "--max-convex-hull", "150"]
    assert args[4:] == FROZEN_STANDARD_005[4:]
    assert "--real-metric" not in args
    assert IY.COACD_PROFILES["thin_wall"]["ladder"] == (0.05, 0.01)


def test_complex_rigid_profile_adds_the_real_metric_flag():
    # Metres, not millimetres: --real-metric thresholds use the mesh's own
    # units and the YCB meshes are in metres (H1a-2 used 20/10/5 and got one
    # hull for every asset).
    args = IY.coacd_args_for(0.01, "complex_rigid")
    assert args[:4] == ["--threshold", "0.01", "--max-convex-hull", "80"]
    assert args[4:len(FROZEN_STANDARD_005)] == FROZEN_STANDARD_005[4:]
    assert args[-1] == "--real-metric"
    assert IY.COACD_PROFILES["complex_rigid"]["ladder"] == (0.02, 0.01, 0.005)


def test_cache_dir_is_unique_per_profile_but_standard_is_unchanged():
    work, oid, threshold = pathlib.Path("/tmp/w"), "003_cracker_box", 0.05
    standard = IY.coacd_cache_dir(work, oid, threshold)
    # the historical path, byte for byte
    assert standard == work / "coacd" / oid / "t0.05"
    assert IY.coacd_cache_dir(work, oid, threshold, "standard") == standard
    paths = {IY.coacd_cache_dir(work, oid, threshold, p)
             for p in ("standard", "thin_wall", "complex_rigid")}
    assert len(paths) == 3
    assert standard in paths


def test_only_the_three_declared_profiles_exist():
    assert set(IY.COACD_PROFILES) == {"standard", "thin_wall", "complex_rigid"}
