"""计划 §5 step 5: where does the appearance pipeline's cost go as N worlds grows?

Eight stages are timed separately because they scale differently by
construction, and the plan asks which one becomes the wall:

  step        MJWarp physics, batched over N in one launch
  state       observe(to_host=True), one device->host copy of (N, nq)
  transform   CPU float64 mj_kinematics + mj_camlight, once PER WORLD
  raster      MJWarp render + get_rgb/get_depth, batched over N
  gs_render   gsplat rasterisation, reported by the service itself
  transmit    socket round trip minus the service's own render time
  composite   depth compositing, once per world per camera
  policy      measured separately (see --policy-batch), not here

Only `step` and `raster` are batched; `transform`, `gs_render`, `transmit` and
`composite` are per-world loops, so the expectation is that they cross over and
dominate somewhere between N=1 and N=32. Measuring that crossover is the point.

Memory is sized before每 N rather than after: CLAUDE.md records a 40-task env
that OOMs at reset, so the sweep checks free VRAM and stops rather than dying.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: E402

_modpath.setup_remote()

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import mjwarp_libero_env as mjwarp_env  # noqa: E402
from scene_composition import composite  # noqa: E402

DEPTH_SCALE = 4.0


def gpu_used_mib(index: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
         f"--id={index}"], capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def gpu_total_mib(index: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
         f"--id={index}"], capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def build_cfg(task_id: int, steps: int, res: int, n: int):
    return OmegaConf.create({
        "task_specs": [{"suite": "libero_10", "task_id": task_id,
                        "training_task_slot": 0}],
        "total_num_envs": n, "max_episode_steps": steps,
        "max_steps_per_rollout_epoch": steps, "auto_reset": False,
        "ignore_terminations": False, "seed": 20260824, "group_size": 1,
        "is_eval": True, "physics_solver": "newton",
        "newton_pivot_floor": True, "freeze_worlds_on_success": True,
        "mjwarp_compatibility": "zero_box_mesh_margins",
        "use_fixed_reset_state_ids": True, "use_ordered_reset_state_ids": True,
        "use_rel_reward": True, "reward_mode": "predicate_progress",
        "reset_gripper_open": True, "nonfinite_guard": True,
        "nonfinite_detect_only": False, "nonfinite_summary_every": 100000,
        "init_params": {"camera_heights": res, "camera_widths": res},
    })


class Stage:
    """Accumulate wall time per stage, synchronising so GPU work is attributed."""

    def __init__(self):
        self.t = {}

    def __call__(self, name):
        return _Timer(self, name)

    def as_ms_per_step(self, steps):
        return {k: round(1e3 * v / steps, 3) for k, v in sorted(self.t.items())}


class _Timer:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.owner.t[self.name] = self.owner.t.get(self.name, 0.0) + (
            time.perf_counter() - self.t0)
        return False


def run_one(n: int, steps: int, res: int, task_id: int, gpu: int, gs_sock: str | None):
    from mjwarp_ccd_kernel_cache_guard import install as ccd_install
    ccd_install()

    base_mib = gpu_used_mib(gpu)
    cfg = build_cfg(task_id, 512, res, n)
    env = mjwarp_env.MJWarpLiberoEnv(cfg, num_envs=n, seed_offset=0)
    sub = env.subs[0]
    mjm = sub.mjm
    after_build = gpu_used_mib(gpu)

    env.reset(randomize=False)
    after_reset = gpu_used_mib(gpu)

    # render context: one for the model, N worlds inside it
    cam_names = (sub.obs_builder.main_camera, sub.obs_builder.wrist_camera)
    cam_ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in cam_names]
    active = [False] * mjm.ncam
    for cid in cam_ids:
        active[cid] = True
    slot = {cid: rank for rank, cid in enumerate(sorted(cam_ids))}
    rc = mjw.create_render_context(
        mjm, nworld=n, cam_res=(res, res), render_rgb=True, render_depth=True,
        cam_active=active, use_shadows=False, enabled_geom_groups=[1])
    dev = sub.env._d.qpos.device
    rgb_bufs = [wp.zeros((n, res, res), dtype=wp.vec3, device=dev) for _ in cam_ids]
    dep_bufs = [wp.zeros((n, res, res), dtype=wp.float32, device=dev) for _ in cam_ids]
    after_rc = gpu_used_mib(gpu)

    gs = None
    if gs_sock:
        # Reuse the closed loop's own client instead of writing a second
        # implementation, but without importing that module (it would build a
        # 7B policy). Take the module-level constants it needs plus the class.
        src = Path("/root/w3_closed_loop.py").read_text()
        i_cls = src.index("class GsClient")
        head = src[src.index("PROTOCOL = "):i_cls]
        body = src[i_cls:src.index(chr(10) + "class ", i_cls + 10)]
        ns: dict = {}
        exec("import json, socket, struct, time" + chr(10)
             + "import numpy as np" + chr(10) + head + body, ns)
        # Compute the artifact digest independently, exactly as the closed loop
        # does: the client verifies it against the service's hello and on every
        # frame, and passing None would disable that check.
        from appearance_gsplat_artifact import file_sha256
        from asset_package import load_package
        root = Path("/root/asset_packages") / "A01"
        pkg = load_package(root / "package.json", expected_asset_id="A01")
        art = Path(pkg["appearance"]["artifact"]["path"])
        art = art if art.is_absolute() else root / art
        gs = ns["GsClient"](gs_sock, file_sha256(art))

    cpu = mujoco.MjData(mjm)
    target_body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "cream_cheese_1_main")
    st = Stage()
    peak = after_rc
    act = torch.zeros((n, 8, 7), dtype=torch.float32)

    for i in range(steps + 2):
        warm = i < 2
        if warm:
            st_local = Stage()
        s = st_local if warm else st

        with s("1_step"):
            env.chunk_step(act)
        with s("2_state"):
            obs = sub.env.observe(to_host=True)
            qpos_all = np.asarray(obs["qpos"], np.float64)
        with s("3_transform"):
            cams_per_world = []
            objs_per_world = []
            for w in range(n):
                cpu.qpos[:] = qpos_all[w]
                mujoco.mj_kinematics(mjm, cpu)
                mujoco.mj_camlight(mjm, cpu)
                payload = []
                for cid, nm, role in zip(cam_ids, cam_names, ("main", "wrist")):
                    T = np.eye(4)
                    T[:3, :3] = np.asarray(cpu.cam_xmat[cid], np.float64).reshape(3, 3)
                    T[:3, 3] = np.asarray(cpu.cam_xpos[cid], np.float64)
                    payload.append({"name": nm, "role": role, "width": res,
                                    "height": res,
                                    "fovy_deg": float(mjm.cam_fovy[cid]),
                                    "near_m": float(mjm.vis.map.znear),
                                    "far_m": float(mjm.vis.map.zfar),
                                    "T_world_camera": [[float(v) for v in r] for r in T]})
                cams_per_world.append(payload)
                To = np.eye(4)
                To[:3, :3] = np.asarray(cpu.xmat[target_body], np.float64).reshape(3, 3)
                To[:3, 3] = np.asarray(cpu.xpos[target_body], np.float64)
                objs_per_world.append([[float(v) for v in r] for r in To])
        with s("4_raster"):
            d = sub.env._d
            mjw.refit_bvh(sub.env._m, d, rc)
            mjw.render(sub.env._m, d, rc)
            for k, cid in enumerate(cam_ids):
                mjw.get_rgb(rc, slot[cid], rgb_bufs[k])
                mjw.get_depth(rc, slot[cid], DEPTH_SCALE, dep_bufs[k])
        with s("5_readback"):
            native_rgb = [np.clip(wp.to_torch(b).detach().cpu().numpy(), 0, 1)
                          for b in rgb_bufs]
            native_dep = [wp.to_torch(b).detach().cpu().numpy() for b in dep_bufs]

        if gs is not None:
            layers_per_world = []
            with s("6_gs_roundtrip"):
                for w in range(n):
                    frame = {"world_index": w, "task_slot": 0,
                             "state_id": f"scale_n{n}", "episode_index": 0,
                             "control_step": i, "physics_substep": 0,
                             "sim_time_s": float(i) * 0.05,
                             "sample_phase": "post_physics_substep"}
                    inst = {"instance_key": "A01_1", "base_key": "A01",
                            "T_world_base": objs_per_world[w]}
                    layers_per_world.append(gs.render(frame, inst, cams_per_world[w]))
            with s("7_composite"):
                for w in range(n):
                    for k in range(len(cam_ids)):
                        nat = (native_rgb[k][w] * 255).astype(np.uint8)
                        z = native_dep[k][w] * DEPTH_SCALE + float(mjm.vis.map.znear)
                        z = np.where(native_dep[k][w] >= 1.0 - 1e-6, 0.0, z).astype(np.float32)
                        lay = layers_per_world[w][k]
                        composite(lay["rgb"], lay["depth_m"], lay["alpha"], nat, z,
                                  alpha_floor=0.5)
        peak = max(peak, gpu_used_mib(gpu))

    result = {
        "N": n, "steps": steps, "res": res, "task_id": task_id,
        "vram_mib": {"baseline": base_mib, "after_model_build": after_build,
                     "after_reset": after_reset, "after_render_ctx": after_rc,
                     "peak": peak,
                     "delta_peak_over_baseline": peak - base_mib},
        "ms_per_control_chunk": st.as_ms_per_step(steps),
    }
    if gs is not None:
        result["gs_service_render_ms_total"] = round(getattr(gs, "render_ms", 0.0), 1)
        result["gs_renders"] = getattr(gs, "renders", 0)
    env.close()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="1,2,4,8,16,32")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--task-id", type=int, default=7)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gs-socket", default="")
    ap.add_argument("--min-free-mib", type=int, default=3000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    total = gpu_total_mib(args.gpu)
    rows = []
    for n in [int(x) for x in args.worlds.split(",")]:
        free = total - gpu_used_mib(args.gpu)
        print(f"\n=== N={n}  free={free} MiB of {total} ===", flush=True)
        if free < args.min_free_mib:
            print(f"[scale] refusing N={n}: only {free} MiB free, "
                  f"below the {args.min_free_mib} MiB floor", flush=True)
            rows.append({"N": n, "skipped": "insufficient_free_vram", "free_mib": free})
            break
        try:
            r = run_one(n, args.steps, args.res, args.task_id, args.gpu,
                        args.gs_socket or None)
        except Exception as exc:  # noqa: BLE001
            print(f"[scale] N={n} failed: {type(exc).__name__}: {exc}", flush=True)
            rows.append({"N": n, "error": f"{type(exc).__name__}: {exc}"})
            break
        rows.append(r)
        print(f"[scale] N={n:3d} peak={r['vram_mib']['peak']} MiB "
              f"(+{r['vram_mib']['delta_peak_over_baseline']} over baseline)  "
              f"{r['ms_per_control_chunk']}", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"rows": rows}, indent=1))
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
