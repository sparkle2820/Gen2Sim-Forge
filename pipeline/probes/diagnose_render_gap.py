"""Per-task MJWarp-vs-MuJoCo render gap, one frame, with ablations.

    python diagnose_render_gap.py --task 8 --selfcheck
    python diagnose_render_gap.py --task 5 --mutate t5_l0_dir_only

What this measured, stated at the strength the evidence supports:

  MJWarp renders `mjLIGHT_DIRECTIONAL` far from MuJoCo. Flipping ONE integer
  (light_type 0 -> 1) on the healthy task 5, position and everything else
  unchanged, moves its render from MAE 4.68 to 39.62. Exactly 4 of 40 LIBERO
  tasks contain such a light and they are exactly the 4 the MJWarp-domain
  fine-tune regressed.

That is a single-field causal isolation plus a 4/40 categorical match -- strong,
but it is NOT "the cause of the regression" end to end. Two gaps remain:

  * The directional light is a MAJOR but not sole contributor. Converting task
    8's back to spot recovers MAE 48.0 -> 33.2, not to ~5; that scene has other
    divergence sources. The clean direction is the additive one (4.68 -> 39.62).
  * Nothing here shows that render MAE CAUSES the policy regression. The link is
    that the two sets coincide exactly. The experiment that would close it is
    the mixed-domain rebuild: same states, both renderings, retrain, and see how
    much of the -7.2pp comes back.

★ Run `--selfcheck` before trusting any negative result. An earlier attempt at
this same question concluded "lights are not the cause" from four ablations
that all returned byte-identical numbers -- because the mutations never reached
the renderer AND the self-check itself moved camera 0 while the observation
renders the NAMED camera `agentview` (index 2). Three compounding mistakes
produced a clean-looking false negative.

Feedback loop: render ONE frame at a FIXED state, print MAE vs official.

Red   = libero_10 task 8 (measured 45-50 MAE)
Green = libero_10 task 5 (measured 5-7 MAE)

★ Self-check first. The previous attempt at this bug applied four different
light mutations and got byte-identical MAE every time, which I read as "lights
are not the cause". Four interventions with zero effect almost certainly means
the interventions never reached the renderer. So before trusting any negative
result, this loop proves it CAN respond: it perturbs something that must change
the image (camera position) and asserts the MAE moves.

usage: renderloop.py [--task N] [--mutate NAME] [--selfcheck]
"""
import argparse, io, os, sys, glob
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _modpath import setup as _modpath_setup; _modpath_setup()
import numpy as np, mujoco, h5py
from PIL import Image
from libero.libero import benchmark, get_libero_path
from diagnose_cpu_mjwarp_trajectory import make_cpu_env
from warp_vec_env import WarpVecEnv
from warp_flow_observation import WarpFlowObservation
from contracts import to_policy_frame_mjwarp

# Overridable: the corpus lives outside the repo and its path is machine-local.
CORPUS = os.environ.get(
    "MJWARP_CORPUS",
    os.path.expanduser("~/openvla-oft/runs_flow_mjwarp/mjwarp_domain_dataset_official"),
)


def matched_frame(task_id, frame=0):
    """(hdf5 state, upstream image) at the SAME physical state.

    ⚠️ The corpus is matched against the upstream **no_noops** variant, so its
    frame k is NOT hdf5 frame k. Rendering hdf5 frame 0 and comparing to
    upstream frame 0 compares two different states -- which is how this loop
    first reported task 5 at MAE 24.6 when the same-state number is 5.6.
    Recover the mapping by replaying the strip (all six motion dims < 1e-6).
    """
    import pyarrow.parquet as pq, hashlib, json
    B = benchmark.get_benchmark_dict()["libero_10"]()
    ref = json.load(open(f"{CORPUS}/filter_manifest.json"))["reference_snapshot"]
    h = lambda a: hashlib.sha256(np.round(np.asarray(a, dtype=np.float64), 5).tobytes()).hexdigest()
    t = pq.read_table(f"{CORPUS}/data/libero_10/task{task_id}.parquet").to_pydict()
    ep = np.array(t["episode_index"]); m = ep == np.unique(ep)[0]
    a_corp = np.stack(np.array(t["actions"])[m]); tgt = h(a_corp)
    img = None
    for p in sorted(glob.glob(f"{ref}/**/*.parquet", recursive=True)):
        tt = pq.read_table(p).to_pydict()
        if "actions" in tt and h(np.stack(tt["actions"])) == tgt:
            c = np.array(tt["image"])[frame]
            b = c["bytes"] if isinstance(c, dict) else c
            img = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32)
            break
    if img is None:
        raise SystemExit(f"task {task_id}: no hash-matched upstream episode")
    demo = os.path.join(get_libero_path("datasets"),
                        *B.get_task_demonstration(task_id).split("/"))
    with h5py.File(demo, "r") as fh:
        for k in fh["data"]:
            ah = fh["data"][k]["actions"][:]
            keep = np.abs(ah[:, :6]).max(axis=1) >= 1e-6
            if keep.sum() == len(a_corp) and np.abs(ah[keep] - a_corp).max() < 1e-4:
                idx = np.where(keep)[0]
                return fh["data"][k]["states"][idx[frame]], img
    raise SystemExit(f"task {task_id}: could not map corpus frames back to a demo")


def render(task_id, mutate=None, frame=0):
    B = benchmark.get_benchmark_dict()["libero_10"]()
    task = B.get_task(task_id)
    cpu = make_cpu_env(task, 20.0, 0)
    mjm = mujoco.MjModel.from_xml_string(cpu.sim.model.get_xml())
    # ★ mutate the CPU-side MjModel before it ever reaches MJWarp. The previous
    # attempt poked `env._m` (the already-uploaded warp model) instead.
    info = mutate(mjm) if mutate else "none"
    state, _ = matched_frame(task_id, frame)
    cpu.set_init_state(state)
    env = WarpVecEnv(mjm, 1, substeps=1, nconmax_per_world=1024,
                     njmax_per_world=1600, use_cuda_graph=False, seed=0,
                     mjwarp_compatibility="zero_box_mesh_margins")
    ob = WarpFlowObservation(env, resolution=256)
    env.set_state(np.asarray(cpu.sim.data.qpos)[None, :],
                  np.asarray(cpu.sim.data.qvel)[None, :])
    img = (ob.images()[0][0].permute(1, 2, 0).cpu().numpy() * 255.0)
    # ★ hflip. `build_mjwarp_demo_dataset.py` flips before writing, and the
    # corpus was verified bit-identical to hflip(live render). Comparing the
    # UNflipped render to the upstream image makes MAE dominated by the flip:
    # it reported task 5 at 24.6 where the same-state, same-convention number
    # is 5.6, and it distorted every ablation delta along with it.
    img = to_policy_frame_mjwarp(img)
    ob.close(); env.close(); cpu.close()
    return img, info


def official(task_id, frame=0):
    """The corpus image = live MJWarp, verified bit-identical earlier. For a
    MuJoCo reference we need the CPU renderer, so use the HF upstream frame."""
    import pyarrow.parquet as pq, hashlib, json
    ref = json.load(open(f"{CORPUS}/filter_manifest.json"))["reference_snapshot"]
    h = lambda a: hashlib.sha256(np.round(np.asarray(a, dtype=np.float64), 5).tobytes()).hexdigest()
    t = pq.read_table(f"{CORPUS}/data/libero_10/task{task_id}.parquet").to_pydict()
    ep = np.array(t["episode_index"]); m = ep == np.unique(ep)[0]
    tgt = h(np.stack(np.array(t["actions"])[m]))
    for p in sorted(glob.glob(f"{ref}/**/*.parquet", recursive=True)):
        tt = pq.read_table(p).to_pydict()
        if "actions" in tt and h(np.stack(tt["actions"])) == tgt:
            c = np.array(tt["image"])[frame]
            b = c["bytes"] if isinstance(c, dict) else c
            return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32)
    raise SystemExit(f"task {task_id}: no hash-matched upstream episode")


def _cam(m, name="agentview"):
    """The observation renders NAMED cameras (agentview / robot0_eye_in_hand),
    and agentview is not index 0. The first self-check moved cam 0 and reported
    'loop is DEAD' -- it had moved a camera nobody renders."""
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    assert i >= 0, f"no camera {name!r}"
    return i


def _shift_agentview(m):
    i = _cam(m)
    m.cam_pos[i] = m.cam_pos[i] + np.array([0.1, 0.0, 0.0])
    return f"agentview(cam{i}) +10cm x"


def _kill_light(m, idx):
    if m.nlight <= idx:
        return f"no light {idx}"
    m.light_active[idx] = 0
    return f"light{idx} off"


def _all_lights_diffuse_zero(m):
    m.light_diffuse[:] = 0.0
    return "all light_diffuse = 0"


def _headlight_off(m):
    before = m.vis.headlight.diffuse.copy()
    m.vis.headlight.diffuse[:] = 0.0
    m.vis.headlight.ambient[:] = 0.0
    m.vis.headlight.specular[:] = 0.0
    return f"headlight off (was diffuse={before})"


def _t8_light0_to_spot(m):
    m.light_type[0] = 0
    return "task8 light0: directional(1) -> spot(0)"


def _t8_light0_spec_down(m):
    m.light_specular[0] = [0.3, 0.3, 0.3]
    return "task8 light0 specular 0.8 -> 0.3"


def _t5_light0_to_directional(m):
    """Make the HEALTHY scene's light resemble the suspect one.

    Adding the suspected cause to a working case is stronger evidence than
    removing it from a broken one: removal can help for many reasons, but if
    ADDING it breaks the healthy scene, it is the cause.
    """
    m.light_type[0] = 1
    m.light_pos[0] = [-1.75, 0.0, 1.6]
    m.light_dir[0] = [0.0, 0.0, -1.0]
    m.light_specular[0] = [0.8, 0.8, 0.8]
    return "task5 light0 -> directional @(-1.75,0,1.6) spec 0.8 (= task8's)"


def _t5_light0_type_only(m):
    m.light_type[0] = 1
    return "task5 light0: spot -> directional (type only, pos unchanged)"


MUTATIONS = {
    "camera_shift": _shift_agentview,          # self-check
    "t8_l0_spot": _t8_light0_to_spot,
    "t8_l0_spec": _t8_light0_spec_down,
    "t5_l0_like_t8": _t5_light0_to_directional,
    "t5_l0_dir_only": _t5_light0_type_only,
    "light0_off": lambda m: _kill_light(m, 0),
    "light1_off": lambda m: _kill_light(m, 1),
    "light2_off": lambda m: _kill_light(m, 2),
    "diffuse_zero": _all_lights_diffuse_zero,
    "headlight_off": _headlight_off,
}


def mae(a, b):
    return float(np.abs(a - b).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=8)
    ap.add_argument("--mutate", default=None)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    _, ref = matched_frame(a.task)
    base, _ = render(a.task)
    print(f"task {a.task}  baseline MAE = {mae(base, ref):.3f}", flush=True)
    if a.selfcheck:
        pert, what = render(a.task, MUTATIONS["camera_shift"])
        d = mae(pert, base)
        print(f"  self-check ({what}): image changed by {d:.3f} MAE  "
              f"-> loop is {'SENSITIVE' if d > 1.0 else 'DEAD (mutations do not reach the renderer)'}")
    elif a.mutate:
        pert, what = render(a.task, MUTATIONS[a.mutate])
        print(f"  mutate={a.mutate} ({what}): MAE vs official = {mae(pert, ref):.3f}  "
              f"(baseline {mae(base, ref):.3f})")
