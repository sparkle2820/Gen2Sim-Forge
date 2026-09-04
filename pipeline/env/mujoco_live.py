#!/usr/bin/env python3
"""
Helper for launching the *native* MuJoCo interactive GUI (the window with the
File / Option / Simulation side panels — i.e. the official ``simulate`` viewer)
on top of a LIBERO / robosuite environment.

LIBERO's ``OffScreenRenderEnv`` hard-codes ``has_renderer=False``, so robosuite's
own ``env.render()`` can never open an on-screen window — that is why the old
scripts could only save an MP4. This helper side-steps that entirely: it attaches
``mujoco.viewer.launch_passive`` directly to the raw ``MjModel`` / ``MjData`` that
robosuite steps in place, so the GUI updates live *without* disturbing the
off-screen renderer used to capture observation images. You get the interactive
window **and** the recorded video from a single pass.

Typical use:

    from mujoco_live import LiveViewer

    env.reset()
    obs = env.regenerate_obs_from_state(init_state)   # launch AFTER the sim exists
    with LiveViewer(env, control_freq=20) as viewer:
        for action in actions:
            obs, r, done, info = env.step(action)
            if not viewer.sync():   # returns False once the user closes the window
                break

Requirements for the GUI to actually appear:
    * A display must be attached ($DISPLAY set / X server running).
    * ``MUJOCO_GL`` must be a windowed backend (``glfw``). Set it BEFORE importing
      mujoco/robosuite, e.g.  ``MUJOCO_GL=glfw python scripts/...``.
"""
import os
import time


def _raw_model_data(env):
    """Return the raw (mujoco.MjModel, mujoco.MjData) that robosuite steps."""
    sim = env.sim
    # Support WarpSimWrapper
    if hasattr(sim, 'get_native_mjmodel_mjdata'):
        return sim.get_native_mjmodel_mjdata()
    return sim.model._model, sim.data._data


class LiveViewer:
    """Passive native-GUI viewer paced to (near) real time.

    Attach it *after* ``env.reset()`` (and any ``regenerate_obs_from_state``),
    because a hard reset rebuilds the underlying MjModel/MjData objects.

    Parameters
    ----------
    env : LIBERO ControlEnv / OffScreenRenderEnv
    control_freq : int
        The env control frequency (Hz). Used to pace ``sync()`` so playback
        looks real-time rather than as-fast-as-the-CPU-allows.
    enabled : bool
        If False, this becomes a no-op (handy for a ``--no-window`` flag).
    camera_id : int | None
        Optional initial free-camera fixed-camera id to track.
    """

    def __init__(self, env, control_freq=20, enabled=True, camera_id=None):
        self.env = env
        self.enabled = enabled
        self.camera_id = camera_id
        self._dt = 1.0 / control_freq if control_freq else 0.0
        self._handle = None
        self._next_frame_time = None
        self._unavailable_reason = None

        if not self.enabled:
            return

        if not os.environ.get("DISPLAY"):
            self._unavailable_reason = (
                "no $DISPLAY — cannot open a GUI window (running headless?)"
            )
            return

        gl = os.environ.get("MUJOCO_GL", "")
        if gl and gl.lower() not in ("glfw", "", "gl"):
            self._unavailable_reason = (
                f"MUJOCO_GL={gl!r} is an off-screen backend; set MUJOCO_GL=glfw "
                "for the interactive window"
            )
            return

        try:
            import mujoco.viewer  # noqa: F401
        except Exception as e:  # pragma: no cover - environment dependent
            self._unavailable_reason = f"mujoco.viewer unavailable: {e!r}"

    # -- context manager --------------------------------------------------
    def __enter__(self):
        self.launch()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # -- lifecycle --------------------------------------------------------
    def launch(self):
        if not self.enabled:
            return None
        if self._unavailable_reason is not None:
            print(f"[live-viewer] disabled: {self._unavailable_reason}")
            return None

        import mujoco.viewer

        model, data = _raw_model_data(self.env)
        self._handle = mujoco.viewer.launch_passive(
            model, data, show_left_ui=True, show_right_ui=True
        )
        if self.camera_id is not None:
            try:
                self._handle.cam.fixedcamid = self.camera_id
                self._handle.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            except Exception:
                pass
        self._next_frame_time = time.time()
        print("[live-viewer] native MuJoCo GUI opened — close the window to stop.")
        return self._handle

    def is_running(self):
        return self._handle is not None and self._handle.is_running()

    def sync(self):
        """Refresh the GUI and pace to real time.

        Returns True while the window is open, False once the user closes it
        (or if no viewer is active, in which case it is a cheap no-op that
        never blocks the caller).
        """
        if self._handle is None:
            return True  # no window: let the caller keep running
        if not self._handle.is_running():
            return False

        self._handle.sync()

        # Pace playback to the control frequency so it looks real-time.
        if self._dt > 0:
            now = time.time()
            sleep_for = self._next_frame_time + self._dt - now
            if sleep_for > 0:
                time.sleep(sleep_for)
                self._next_frame_time += self._dt
            else:
                # Fell behind; resync the clock to avoid a burst of catch-up.
                self._next_frame_time = now
        return True

    def close(self):
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
            self._handle = None
