#!/usr/bin/env python
"""W5 step 6 check: build libero_10 t0 with and without the G01 swap, compare
the tomato_sauce body (mass, inertia, geoms) and let each scene settle from
init state 0 on CPU MuJoCo -- the generated can must neither pop out of the
table nor sink.  Run in openvla-oft-mj313 with MUJOCO_GL=egl."""
import json
import sys

sys.path.insert(0, "/root/a07_testrepo/pipeline/env"); sys.path.insert(0, "/root/a07_testrepo/pipeline"); sys.path.insert(0, "/root/x2")
import _modpath  # noqa: F401,E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from warp_vec_env import libero_model_and_inits  # noqa: E402

SWAP = {"tomato_sauce": "/root/asset_packages/G01/libero_object/tomato_sauce.xml"}


def describe(m, needle="tomato_sauce"):
    for b in range(m.nbody):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if n and needle in n and n.endswith("_main"):
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            vis = [g for g in gs if m.geom_group[g] == 1]; col = [g for g in gs if m.geom_contype[g] or m.geom_conaffinity[g]]
            return {"body": n, "id": b, "mass": float(m.body_mass[b]), "inertia": m.body_inertia[b].tolist(),
                    "ngeom": len(gs), "visual": [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), int(m.geom_type[g])) for g in vis],
                    "collision_types": sorted({int(m.geom_type[g]) for g in col}), "n_collision": len(col)}


def settle(m, inits, steps=600):
    d = mujoco.MjData(m)
    s = inits[0]; d.qpos[:] = s[1:1 + m.nq]; d.qvel[:] = s[1 + m.nq:1 + m.nq + m.nv]
    mujoco.mj_forward(m, d)
    info = describe(m); b = info["id"]
    z0 = float(d.xpos[b][2]); zs = []
    for i in range(steps):
        mujoco.mj_step(m, d)
        if i % 100 == 99: zs.append(round(float(d.xpos[b][2]), 5))
    # penetration proxy: deepest contact distance involving the body's geoms
    pen = 0.0
    for c in range(d.ncon):
        con = d.contact[c]
        if m.geom_bodyid[con.geom1] == b or m.geom_bodyid[con.geom2] == b:
            pen = min(pen, float(con.dist))
    return {"z0": z0, "z_every_100": zs, "z_drift_mm": (zs[-1] - z0) * 1000, "min_contact_dist_mm": pen * 1000,
            "qvel_l2_end": float(np.linalg.norm(d.qvel))}


out = {}
m, inits, task, _ = libero_model_and_inits("libero_10", 0)
out["benchmark"] = {"desc": describe(m), "settle": settle(m, inits)}
print("benchmark:", json.dumps(out["benchmark"]), flush=True)
import x2_swap  # noqa: E402
x2_swap.install(SWAP)
m2, inits2, _, _ = libero_model_and_inits("libero_10", 0)
assert m2.nq == m.nq and m2.nv == m.nv, (m2.nq, m.nq)
out["swapped"] = {"desc": describe(m2), "settle": settle(m2, inits2), "same_inits": bool(np.array_equal(inits, inits2))}
print("swapped:  ", json.dumps(out["swapped"]), flush=True)
# the CPU judge builds through OffScreenRenderEnv: confirm it also gets the swap
from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402
import os  # noqa: E402
bench = benchmark.get_benchmark_dict()["libero_10"](); t = bench.get_task(0)
env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=128, camera_widths=128)
env.reset(); jm = env.sim.model._model
out["judge_env"] = describe(jm)
print("judge env:", json.dumps(out["judge_env"]), flush=True)
env.close()
json.dump(out, open("/root/x2/scene_check.json", "w"), indent=1)
print("DONE")
