#!/usr/bin/env python3
"""
Live GUI for WarpVecEnv where the PICTURE ITSELF is produced by mujoco_warp's
built-in batch renderer (ray tracing on Warp BVHs) — NOT by native MuJoCo GL.

Pipeline per frame:  warp state → mjw.refit_bvh → mjw.render → mjw.get_rgb
                     → image shown in a lightweight OpenCV window.
No mujoco.viewer / MjData / OpenGL context anywhere in the loop; the window is
just a display surface for the frames mjw ray-traced on the GPU.

Modes (same semantics as before):
  --mode kinematic  (default) push the expert demo's recorded per-frame qpos into
                    the warp state and render it → you SEE the task motion.
  --mode dynamics   warp actually simulates (zero ctrl → arm settles, objects rest).

Behavior: plays through, then HOLDS the last frame until you close the window
(press q / Esc or close the window). --loop repeats forever.

Run (local):
  source ~/miniconda3/bin/activate openvla-oft
  export PYTHONPATH=~/sim/mujoco_warp:$PYTHONPATH
  python scripts/warp_vec_gui.py --task_id 0                    # kinematic
  python scripts/warp_vec_gui.py --task_id 0 --mode dynamics
(no MUJOCO_GL needed for the GUI itself — mjw rendering is GL-free; the one-time
LIBERO model extraction still uses whatever MUJOCO_GL is set, egl by default.)
"""
import argparse
import os
import sys
import time

import numpy as np
import h5py
from libero.libero import benchmark, get_libero_path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _modpath import setup as _modpath_setup; _modpath_setup()
from warp_vec_env import WarpVecEnv, libero_model_and_inits


def load_demo_states(suite, task_id, episode_id, nq):
    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    h5 = os.path.join(get_libero_path("datasets"), task.problem_folder, f"{task.name}_demo.hdf5")
    with h5py.File(h5, "r") as f:
        d = f["data"]
        demo = d[list(d.keys())[episode_id]]
        states = demo["states"][:]           # (T, 1+nq+nv): time, qpos, qvel
    return states[:, 1:1 + nq].copy()         # per-frame qpos (T, nq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--episode_id", type=int, default=0)
    ap.add_argument("--mode", choices=["kinematic", "dynamics"], default="kinematic")
    ap.add_argument("--camera", default="agentview",
                    help="model camera to render (e.g. agentview, frontview, robot0_eye_in_hand)")
    ap.add_argument("--res", type=int, default=512, help="mjw render resolution (square); higher = sharper but slower")
    ap.add_argument("--display", type=int, default=640, help="window display size (upscaled)")
    ap.add_argument("--worlds", type=int, default=1, help="warp worlds (world 0 is shown)")
    ap.add_argument("--steps", type=int, default=400, help="dynamics-mode step count")
    ap.add_argument("--fps", type=float, default=20.0, help="playback rate (Hz)")
    ap.add_argument("--simplify", action="store_true", help="use simplified collision model")
    ap.add_argument("--shadows", action="store_true", help="enable ray-traced shadows (slower)")
    ap.add_argument("--loop", action="store_true", help="replay repeatedly until window closed")
    ap.add_argument("--no-window", action="store_true", help="headless smoke (render but no GUI)")
    args = ap.parse_args()

    mjm, inits, task, xml = libero_model_and_inits(args.suite, args.task_id)
    if args.simplify:
        from warp_collision_simplify import merge_object_collision
        mjm, _ = merge_object_collision(mjm, xml)
    env = WarpVecEnv(mjm, args.worlds, init_states=inits,
                     nconmax_per_world=(64 if args.simplify else 1024),
                     njmax_per_world=(128 if args.simplify else 1600),
        substeps=1,  # viewer; stepping cadence is the GUI's own
    )
    env.enable_render(width=args.res, height=args.res,
                      camera=args.camera, use_shadows=args.shadows)

    print("=" * 62)
    print(f"  MJWARP GUI — {task.language}")
    print(f"  mode={args.mode}  worlds={args.worlds}  camera={args.camera}")
    print(f"  renderer=mujoco_warp ray tracer (GPU, no GL)  res={args.res}")
    print("=" * 62)

    if args.mode == "kinematic":
        qtraj = load_demo_states(args.suite, args.task_id, args.episode_id, mjm.nq)
        env.set_state(np.tile(qtraj[0], (args.worlds, 1)))
        n_frames = len(qtraj)
    else:
        env.reset(randomize=False)
        n_frames = args.steps
    zero = np.zeros((args.worlds, mjm.nu), dtype=np.float32)

    def advance(i):
        if args.mode == "kinematic":
            env.set_state(np.tile(qtraj[i], (args.worlds, 1)))
        else:
            env.step(zero, return_obs=False)

    def frame():
        return env.render()[0]                       # world 0, (H, W, 3) uint8

    if args.no_window:  # headless smoke: exercise render path, save a png
        for i in range(min(n_frames, 5)):
            advance(i)
        img = frame()
        out = "/tmp/mjw_gui_smoke.png"
        try:
            import imageio.v2 as imageio
            imageio.imwrite(out, img)
        except Exception:
            out = "(imageio unavailable)"
        print(f"headless smoke OK ({args.mode}); frame mean={img.mean():.1f} saved={out}")
        env.close()
        return

    import cv2
    win = "mjwarp"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.display, args.display)

    def show(img) -> bool:
        """Display one mjw-rendered frame; False if the user closed/quit."""
        disp = cv2.resize(img[:, :, ::-1], (args.display, args.display),
                          interpolation=cv2.INTER_LINEAR)    # RGB->BGR for cv2
        cv2.imshow(win, disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return False
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        return True

    print("  window open — press q / Esc or close it to exit.")
    dt = 1.0 / args.fps
    running = True
    while running:
        for i in range(n_frames):
            t0 = time.perf_counter()
            advance(i)
            if not show(frame()):
                running = False
                break
            sleep = dt - (time.perf_counter() - t0)
            if sleep > 0:
                time.sleep(sleep)
        else:
            if args.loop:
                if args.mode == "kinematic":
                    env.set_state(np.tile(qtraj[0], (args.worlds, 1)))
                else:
                    env.reset(randomize=False)
                continue
            # HOLD on the last frame until the window is closed.
            print("  playback done — window held; close it (or q/Esc) when finished.")
            last = frame()
            while show(last):
                time.sleep(1.0 / 30.0)
            running = False

    cv2.destroyAllWindows()
    env.close()
    print("Done.")
    # Skip Python atexit teardown (warp CUDA context destructors can segfault on
    # exit); the run is complete at this point.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
