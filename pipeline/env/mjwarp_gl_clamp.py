#!/usr/bin/env python3
"""MJWarp shading composed in MuJoCo's order, not MJWarp's.

## The difference, in one line each

    MuJoCo (fixed-function GL)   min(Σ light, 1) * base_color  + specular
    MJWarp  (as shipped)         min(base_color * Σ light + specular, 1)

Fixed-function OpenGL clamps the lit primary colour to [0,1] **before** the
texture combine stage (`GL_MODULATE`), and MuJoCo's rasteriser is fixed-function.
MJWarp's raycaster multiplies first and clamps at the very end. The two agree
exactly whenever `Σ light <= 1`; they diverge only where a surface is
over-illuminated, and there they diverge by a lot.

## Why this is the libero_10 t2/3/8/9 render gap

Measured on t8, `table_visual`, agentview, one pinned state, both engines fed the
same `MjModel` (`probe_scale.py`):

    scale on every light   CPU R    MJWarp R   ratio   table MAE
              2.00         198.1     255.0     1.287     74.60
              1.00         198.0     255.0     1.288     71.99
              0.60         197.6     186.5     0.944     12.80
              0.40         144.8     124.2     0.857     19.53
              0.25          90.5      77.4     0.855     12.39
              0.15          54.3      46.3     0.852      7.63

MuJoCo's table does not move at all between scale 0.6 and scale 2.0 -- it is
pinned at 198 = 255 * 0.777, i.e. the clamp is saturated and what remains is the
wood texture's own colour. Below the clamp point MuJoCo is exactly linear in the
scale (90.5 * 0.15/0.25 = 54.3, measured 54.3). MJWarp is linear all the way up
until it clamps at 255. That is the whole shape of the bug.

Those four tasks are the four that carry a THIRD light -- a `mjLIGHT_DIRECTIONAL`
pointing straight down (0,0,-1) with diffuse 0.8 -- over a table whose normal is
straight up, so `ndotl == 1` and `Σ light` clears 1.0 across the whole tabletop.
The other 36 tasks have two spot lights that do not.

⚠️ This does NOT close the gap to zero, and it is not supposed to. In the
unclamped regime MJWarp still sits at 0.852-0.857 of MuJoCo (see the table
above), which is a second, smaller, *separate* difference -- it is what the 36
healthy tasks' MAE 5-7 is made of, and it is untouched here.

## Direction of the change

`CONTEXT.md` makes CPU MuJoCo the judge. This moves MJWarp toward MuJoCo and
touches nothing on the MuJoCo side, no metric, and no threshold.

## Why a source patch and not a fork

`mujoco_warp._src.render.render` builds its megakernel inline from module-level
statics; there is no hook between "accumulate light" and "multiply by
base_color". Rewriting six accumulation statements in a re-exec'd copy of the
module is smaller and easier to audit than vendoring 1000 lines that would then
drift. `compare_three_renderers.patch_newton_annotations` uses the same shape.

⚠️ Every anchor must be found or `build()` raises. A patch that silently matched
nothing would produce a renderer identical to the stock one while every caller
believed it was patched -- the exact silent-no-op failure this repo keeps
hitting. `selfcheck()` additionally proves at runtime that the patched kernel
produces a DIFFERENT image where it must and a BIT-IDENTICAL one where it must
not.
"""
from __future__ import annotations

import importlib.util
import os
import sys

MODULE_NAME = "mujoco_warp._src.render_glclamp"

# (anchor, replacement, expected occurrences). Anchors are whole statements
# copied verbatim from upstream; a whitespace-only upstream edit will trip the
# count check rather than silently skip.
_SUBS = [
    (
        "    result = wp.vec3(0.0)\n"
        "    if wp.static(rc_static[\"enable_emission\"]):\n"
        "      result = base_color * mat_emis\n",
        # `light_acc` carries everything that fixed-function GL puts into the
        # primary colour (emission + ambient + diffuse). `spec_acc` carries the
        # secondary colour, which GL adds AFTER the texture stage -- MJWarp
        # already adds specular outside `base_color`, so it needs no change.
        "    light_acc = wp.vec3(0.0)\n"
        "    spec_acc = wp.vec3(0.0)\n"
        "    if wp.static(rc_static[\"enable_emission\"]):\n"
        "      light_acc = wp.vec3(mat_emis, mat_emis, mat_emis)\n",
        1,
    ),
    (
        "        result = result + wp.cw_mul(base_color, wp.static(rc_static[\"headlight_ambient\"]))",
        "        light_acc = light_acc + wp.static(rc_static[\"headlight_ambient\"])",
        1,
    ),
    (
        "        result = result + base_color * NO_LIGHT_AMBIENT_FALLBACK",
        "        light_acc = light_acc + wp.vec3(NO_LIGHT_AMBIENT_FALLBACK, "
        "NO_LIGHT_AMBIENT_FALLBACK, NO_LIGHT_AMBIENT_FALLBACK)",
        1,
    ),
    (
        "            result = result + wp.cw_mul(base_color, light_ambient[worldid % light_ambient.shape[0], light_index])",
        "            light_acc = light_acc + light_ambient[worldid % light_ambient.shape[0], light_index]",
        1,
    ),
    (
        "      result = result + wp.cw_mul(base_color, diff_rgb) + spec_rgb",
        "      light_acc = light_acc + diff_rgb\n      spec_acc = spec_acc + spec_rgb",
        1,
    ),
    (
        "      result = result + wp.cw_mul(base_color, hl_diff) + hl_spec",
        "      light_acc = light_acc + hl_diff\n      spec_acc = spec_acc + hl_spec",
        1,
    ),
    (
        "    hit_color = wp.min(result, wp.vec3(1.0, 1.0, 1.0))",
        # The clamp MuJoCo applies to the primary colour, then the texture
        # combine, then the final framebuffer clamp.
        "    light_acc = wp.min(light_acc, wp.vec3(1.0, 1.0, 1.0))\n"
        "    light_acc = wp.max(light_acc, wp.vec3(0.0, 0.0, 0.0))\n"
        "    result = wp.cw_mul(base_color, light_acc) + spec_acc\n"
        "    hit_color = wp.min(result, wp.vec3(1.0, 1.0, 1.0))",
        1,
    ),
]


def upstream_source_path() -> str:
    import mujoco_warp

    return os.path.join(os.path.dirname(mujoco_warp.__file__), "_src", "render.py")


def patched_source() -> str:
    src = open(upstream_source_path()).read()
    for anchor, replacement, expect in _SUBS:
        found = src.count(anchor)
        if found != expect:
            raise RuntimeError(
                f"mjwarp_gl_clamp: anchor found {found}x, expected {expect}x in "
                f"{upstream_source_path()}.\n--- anchor ---\n{anchor}\n"
                f"Upstream's shading loop changed. Re-derive the patch against the "
                f"new source; do NOT relax this check -- a patch that matches "
                f"nothing renders exactly like the stock renderer while every "
                f"caller believes otherwise."
            )
        src = src.replace(anchor, replacement)
    return src


_module = None

# ⚠️ The patched text has to exist AS A FILE. Warp does not compile the Python
# it is handed: `warp.codegen.Adjoint` re-reads the kernel function's source
# through `inspect.getsource`, i.e. from `co_filename` on disk. `exec`-ing the
# patched string into a module therefore produced a module whose Python was
# patched and whose *kernel* was re-parsed from the stock file -- a renderer
# that was patched everywhere except the one place that mattered. `selfcheck()`
# caught it (over-lit scene changed by 0.000); nothing else would have.
GENERATED_DIR = os.environ.get(
    "MJWARP_GL_CLAMP_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "embodied_sim_pipeline"),
)


def generated_source_path() -> str:
    return os.path.join(GENERATED_DIR, "render_glclamp.py")


def build():
    """The patched `mujoco_warp._src.render` module. Built once per process."""
    global _module
    if _module is not None:
        return _module
    import mujoco_warp  # noqa: F401  (ensures the package is importable first)

    src = patched_source()
    out = generated_source_path()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Rewritten every build: the file is a derived artifact of whatever
    # mujoco_warp is installed right now, and a stale one would be a patch
    # against a version that is no longer there.
    with open(out, "w") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location(MODULE_NAME, out)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(MODULE_NAME, None)
        raise
    if not hasattr(module, "render"):
        sys.modules.pop(MODULE_NAME, None)
        raise RuntimeError("mjwarp_gl_clamp: patched module has no `render`")
    _module = module
    return module


def render(m, d, rc):
    """Drop-in for `mujoco_warp.render` with MuJoCo's clamp order."""
    return build().render(m, d, rc)


def selfcheck(verbose: bool = True) -> dict:
    """Prove the patch reaches the renderer, and only where it should.

    Two directions, because either one alone is passable by a no-op:

      * an over-lit surface must render DIFFERENTLY from stock, and darker;
      * the same scene with every light scaled down until nothing clamps must
        render BIT-IDENTICALLY to stock, because below the clamp the two
        compositions are algebraically the same expression.

    A patch that did nothing passes the second and fails the first. A patch that
    broke the shading passes the first and fails the second.
    """
    import numpy as np
    import mujoco
    import mujoco_warp as mjw

    import warp_flow_observation as wfo
    from warp_vec_env import WarpVecEnv, libero_model_and_inits

    def _render(mjm, patched):
        env = WarpVecEnv(mjm, 1, nconmax_per_world=1024, njmax_per_world=1600,
                         use_cuda_graph=False, seed=0,
                         mjwarp_compatibility="disable_multiccd_nativeccd",
                         substeps=1)
        # ⚠️ Without a state the whole scene sits collapsed at the origin, the
        # camera sees nothing, and BOTH renders come back as a uniform
        # background colour -- which compares equal and reads as "the patch does
        # nothing". The first version of this self-check did exactly that and
        # reported 0.000 twice; `_populated` below is why it cannot happen
        # again silently.
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = mjm.qpos0
        mujoco.mj_forward(mjm, mjd)
        env.set_state(np.asarray(mjd.qpos, dtype=np.float64)[None, :],
                      np.asarray(mjd.qvel, dtype=np.float64)[None, :])
        obs = wfo.WarpFlowObservation(env, resolution=128, gl_clamp_order=patched)
        img = obs.images()[0][0].permute(1, 2, 0).cpu().numpy()
        obs.close(); env.close()
        return (img * 255).round().clip(0, 255).astype(np.uint8)

    def _populated(img, tag):
        """Refuse to draw a conclusion from an image that is all background."""
        bg = np.array([0.1, 0.1, 0.2]) * 255.0
        frac = float((np.abs(img.astype(float) - bg).max(axis=2) < 2.0).mean())
        if frac > 0.90:
            raise RuntimeError(
                f"mjwarp_gl_clamp selfcheck: the {tag} render is {frac:.1%} "
                f"background -- nothing was shaded, so any comparison between "
                f"two such images is vacuous.")
        return frac

    mjm, *_ = libero_model_and_inits("libero_10", 8)
    stock, patched = _render(mjm, False), _render(mjm, True)
    _populated(stock, "over-lit")
    lit = np.abs(stock.astype(int) - patched.astype(int)).mean()
    darker = float(patched.astype(float).mean() - stock.astype(float).mean())

    dim, *_ = libero_model_and_inits("libero_10", 8)
    for arr in (dim.light_diffuse, dim.light_ambient, dim.light_specular):
        arr[:] = np.asarray(arr) * 0.15
    for arr in (dim.vis.headlight.diffuse, dim.vis.headlight.ambient,
                dim.vis.headlight.specular):
        arr[:] = np.asarray(arr) * 0.15
    d_stock, d_patched = _render(dim, False), _render(dim, True)
    _populated(d_stock, "dim")
    same = np.abs(d_stock.astype(int) - d_patched.astype(int)).max()

    out = {"overlit_mean_abs_change": float(lit),
           "overlit_mean_brightness_delta": darker,
           "dim_max_abs_change": int(same)}
    ok = lit > 1.0 and darker < 0.0 and same == 0
    out["ok"] = bool(ok)
    if verbose:
        print(f"gl_clamp selfcheck: over-lit scene changed by {lit:.3f} "
              f"(must be > 1), brightness delta {darker:+.2f} (must be < 0) ; "
              f"dim scene max change {same} (must be 0) -> "
              f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        raise RuntimeError(f"mjwarp_gl_clamp selfcheck failed: {out}")
    return out


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _modpath import setup as _modpath_setup; _modpath_setup()
    selfcheck()
