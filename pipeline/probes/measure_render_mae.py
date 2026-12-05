"""Render MAE over MULTIPLE states per task -- the thorough version.

⚠ Do not delete this as "duplicated by the builder's render gate". They measure
the same quantity at different strengths: the gate in
`build_mjwarp_demo_dataset.py` samples the FIRST FRAME of each task only, while
this samples `N_STATES` initial states. The gate is the cheap in-line check; this
is the instrument.

📌 The cross-suite figures reported on 2026-08-15 (libero_object 38.1,
libero_spatial 13.3) came from the GATE, i.e. one frame per task. Within-suite
spread was tiny (37.95-38.20 across ten tasks), which is consistent with the gap
being scene-level and stable -- but one frame per task is a weaker basis than
those numbers were presented on, and re-running this script is how to firm them up.

Render MAE for libero_10 -- the suite that degraded worst (-56pp) and the only
one the fidelity audit never covered.

The other three suites line up: object MAE 41.8 -> -23.2pp, spatial 12.1 -> -9.4,
goal 12.4 -> -5.2.  With libero_10 measured the "render discrepancy drives the
degradation" story is either closed on four points or cleanly refuted -- which is
worth more than another task-level proxy (see docs/09 6.7 for why those failed).

Method mirrors the original audit: write the SAME authoritative state into both
engines, render, compare.  No policy, no stepping -- the only variable is the
renderer.
"""
import tempfile
import os, sys, glob, json
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np, mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_vec_env import WarpVecEnv                      # noqa: E402
from warp_flow_observation import WarpFlowObservation    # noqa: E402
from contracts import to_policy_frame_cpu, to_policy_frame_mjwarp

SUITES = sys.argv[1:] or ["libero_10", "libero_object", "libero_spatial", "libero_goal"]
N_STATES = int(os.environ.get("N_STATES", "16"))
RES = 256
bd = benchmark.get_benchmark_dict()
out = {}

for suite in SUITES:
    ts = bd[suite]()
    per_task = []
    for tid in range(ts.n_tasks):
        task = ts.get_task(tid)
        xml = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        try:
            cpu = OffScreenRenderEnv(bddl_file_name=xml, camera_heights=RES, camera_widths=RES)
            cpu.seed(0); cpu.reset()
            inits = ts.get_task_init_states(tid)
            model_xml = cpu.env.sim.model.get_xml()
            mjd = cpu.env.sim.data._data
            wm = mujoco.MjModel.from_xml_string(model_xml)
            we = WarpVecEnv(wm, 1, nconmax_per_world=1024, njmax_per_world=1600,
                            use_cuda_graph=False, seed=0,
                            mjwarp_compatibility="disable_multiccd_nativeccd",
                substeps=1,  # renders only; never steps
            )
            wo = WarpFlowObservation(we, resolution=RES)
            maes = []
            for k in range(min(N_STATES, len(inits))):
                obs = cpu.set_init_state(inits[k])
                we.set_state(np.asarray(mjd.qpos, dtype=np.float64)[None, :],
                             np.asarray(mjd.qvel, dtype=np.float64)[None, :])
                m_t, _ = wo.images()
                mj = (m_t[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                mj = to_policy_frame_mjwarp(mj)
                cp = to_policy_frame_cpu(obs["agentview_image"])
                if cp.shape != mj.shape:
                    raise RuntimeError("shape mismatch %s vs %s" % (cp.shape, mj.shape))
                maes.append(float(np.abs(cp.astype(int) - mj.astype(int)).mean()))
            per_task.append({"task_id": tid, "n_states": len(maes),
                             "mae": round(float(np.mean(maes)), 2)})
            print("  %s t%d  MAE %.2f  (n=%d)" % (suite, tid, np.mean(maes), len(maes)), flush=True)
            cpu.close()
        except Exception as e:
            per_task.append({"task_id": tid, "error": repr(e)[:160]})
            print("  %s t%d  FAILED %r" % (suite, tid, e), flush=True)
    ok = [t["mae"] for t in per_task if "mae" in t]
    out[suite] = {"per_task": per_task,
                  "suite_mae": round(float(np.mean(ok)), 2) if ok else None,
                  "n_tasks_ok": len(ok)}
    print("== %s suite MAE = %s (%d/%d tasks) ==" % (suite, out[suite]["suite_mae"], len(ok), ts.n_tasks), flush=True)

out_path = os.path.join(os.environ.get("TMP", tempfile.gettempdir()),
                        "libero10_mae.json")
json.dump(out, open(out_path, "w"), indent=2)
print(f"wrote {out_path}")
print(json.dumps({k: v["suite_mae"] for k, v in out.items()}, indent=2))
