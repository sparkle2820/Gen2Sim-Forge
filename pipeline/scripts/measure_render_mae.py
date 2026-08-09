"""Render MAE for libero_10 -- the suite that degraded worst (-56pp) and the only
one the fidelity audit never covered.

The other three suites line up: object MAE 41.8 -> -23.2pp, spatial 12.1 -> -9.4,
goal 12.4 -> -5.2.  With libero_10 measured the "render discrepancy drives the
degradation" story is either closed on four points or cleanly refuted -- which is
worth more than another task-level proxy (see docs/09 6.7 for why those failed).

Method mirrors the original audit: write the SAME authoritative state into both
engines, render, compare.  No policy, no stepping -- the only variable is the
renderer.
"""
import os, sys, glob, json
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np, mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

sys.path.insert(0, "$PROJECT_ROOT/scripts")
from warp_vec_env import WarpVecEnv                      # noqa: E402
from warp_flow_observation import WarpFlowObservation    # noqa: E402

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
                            mjwarp_compatibility="disable_multiccd_nativeccd")
            wo = WarpFlowObservation(we, resolution=RES)
            maes = []
            for k in range(min(N_STATES, len(inits))):
                obs = cpu.set_init_state(inits[k])
                we.set_state(np.asarray(mjd.qpos, dtype=np.float64)[None, :],
                             np.asarray(mjd.qvel, dtype=np.float64)[None, :])
                m_t, _ = wo.images()
                mj = (m_t[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
                mj = np.ascontiguousarray(mj[:, ::-1])
                cp = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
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

json.dump(out, open("$TMP/libero10_mae.json", "w"), indent=2)
print(json.dumps({k: v["suite_mae"] for k, v in out.items()}, indent=2))
