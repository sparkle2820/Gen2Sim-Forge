#!/usr/bin/env python3
"""
Collision-geometry simplification for GPU-parallel throughput.

Why: on LIBERO the batched `mjw.step` cost is dominated by the COLLISION pipeline
(with contacts off the batched step is flat in N and ~2x faster; measured). The
task objects ship heavy convex-decomposition collision — e.g. the black bowl is
80 collision boxes — which (a) inflates the per-step collision-pipeline cost and,
worse, (b) forces a large `nconmax`/`njmax` budget, and that budget is itself an
O(N * budget) cost driver (measured: fixed N=32, con 128->256 = 26->35 ms) and
the thing that OOMs at large N.

`merge_object_collision` replaces each task object's cloud of collision geoms with
a single bounding box (computed from the compiled AABBs, in the body frame),
leaving the robot and arena/table untouched for physical realism. Fewer, simpler
contacts then let you set a TINY nconmax/njmax, which is where the real win comes
from: measured ~1.9x/step at N=32 and, more importantly, far higher reachable N
(smaller memory footprint) -> higher total throughput (env-steps/s).

This is deliberately coarse (bounding box, not convex hull): a throughput-oriented
RL training variant trades contact fidelity for speed. Keep an unsimplified env
for final validation.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import mujoco

# Bodies whose collision geometry we KEEP as-is (robot links, gripper, static arena).
DEFAULT_KEEP = ("robot0", "gripper0", "table", "bin", "arena", "wall", "floor", "world", "mount")


def _geom_corners_body(mjm, i):
    """8 corners of geom i's AABB, expressed in its BODY frame."""
    ab = mjm.geom_aabb[i]
    center, half = ab[:3], ab[3:]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, mjm.geom_quat[i])
    R = R.reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return mjm.geom_pos[i] + (center + signs * half) @ R.T


def merge_object_collision(mjm: "mujoco.MjModel", xml: str, *, keep=DEFAULT_KEEP):
    """Return (new_mjm, stats). Merge each task-object body's collision geoms into
    one bounding box; robot/arena untouched. `mjm` must be the compiled model that
    `xml` produced (used for AABB geometry)."""
    # 1) find object collision geoms, grouped by owning body; remember names.
    by_body = defaultdict(list)
    names = set()
    for i in range(mjm.ngeom):
        if not (mjm.geom_contype[i] or mjm.geom_conaffinity[i]):
            continue
        bn = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, mjm.geom_bodyid[i]) or ""
        if any(s in bn for s in keep):
            continue
        by_body[bn].append(i)
        gn = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i)
        if gn:
            names.add(gn)

    # 2) union AABB (body frame) per object body.
    union = {}
    for bn, idxs in by_body.items():
        corners = np.vstack([_geom_corners_body(mjm, i) for i in idxs])
        lo, hi = corners.min(0), corners.max(0)
        union[bn] = (0.5 * (lo + hi), 0.5 * (hi - lo))

    # 3) XML surgery: drop the named collision geoms, add one box per body.
    root = ET.fromstring(xml)
    removed = 0
    for body in root.iter("body"):
        bn = body.get("name")
        if bn not in union:
            continue
        for g in list(body.findall("geom")):
            if g.get("name") in names:
                body.remove(g)
                removed += 1
        c, h = union[bn]
        ET.SubElement(body, "geom", {
            "type": "box",
            "size": f"{h[0]:.5f} {h[1]:.5f} {h[2]:.5f}",
            "pos": f"{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}",
            "contype": "1", "conaffinity": "1", "group": "0",
        })

    new_mjm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    n_coll = lambda m: int(np.sum((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
    stats = {
        "bodies_merged": len(union),
        "geoms_removed": removed,
        "collision_geoms_before": n_coll(mjm),
        "collision_geoms_after": n_coll(new_mjm),
    }
    return new_mjm, stats


if __name__ == "__main__":
    import os
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    b = benchmark.get_benchmark_dict()["libero_spatial"](); t = b.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    e = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64); e.reset()
    mjm = e.sim.model._model; xml = e.sim.model.get_xml(); e.close()
    _, stats = merge_object_collision(mjm, xml)
    print(stats)
