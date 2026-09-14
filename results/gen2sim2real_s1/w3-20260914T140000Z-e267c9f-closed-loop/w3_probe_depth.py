"""W3 probe A2: what does MJWarp's depth buffer mean?

The scene probe read values in [0.48, 1.00] on agentview with a maximum of
exactly 1.0000, and ``depth_scale=0.5`` multiplied the buffer by a median of
1.2064 rather than 0.5.  Neither of those is what a plain metric depth does,
and compositing a 3DGS field against a buffer whose units are guessed is how
an object ends up floating in front of the gripper holding it.

So this measures it on a model whose answer is known by construction, the
same way ``stage1a_conditioning.measure_mujoco_depth_convention`` does for
MuJoCo's rasteriser: a wall perpendicular to the view axis at a known
distance.  For such a wall

    the centre pixel gives the true distance under either convention;
    an off-axis pixel is LARGER under ray distance (by sec theta) and
    IDENTICAL under camera-z.

Two walls at two distances then fix the scale: if the buffer is metres the
readings equal the distances; if it is normalised the two readings pin the
affine map.
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

RES = 128
FOVY = 45.0


def wall_at(distance: float) -> str:
    return """
<mujoco>
  <visual><map znear="0.001" zfar="50"/></visual>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <camera name="dcam" pos="0 %f 0" quat="0.7071068 0.7071068 0 0" fovy="%f"/>
    <geom name="wall" type="box" size="4 0.001 4" pos="0 0 0" rgba="0.8 0.8 0.8 1"/>
  </worldbody>
</mujoco>""" % (-distance, FOVY)


def read(distance: float, depth_scale: float = 1.0):
    mjm = mujoco.MjModel.from_xml_string(wall_at(distance))
    d0 = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, d0)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, d0, nworld=1)
    rc = mjw.create_render_context(
        mjm, nworld=1, cam_res=(RES, RES), render_rgb=False, render_depth=True,
        cam_active=[True], use_shadows=False, enabled_geom_groups=[0])
    mjw.refit_bvh(m, d, rc)
    mjw.render(m, d, rc)
    out = wp.zeros((1, RES, RES), dtype=wp.float32, device=d.qpos.device)
    mjw.get_depth(rc, 0, depth_scale, out)
    return wp.to_torch(out)[0].cpu().numpy()


print("fovy %.1f deg, %dx%d, wall perpendicular to the view axis" % (FOVY, RES, RES))
c = RES // 2
rows = []
for dist in (0.5, 1.0, 2.0):
    dep = read(dist)
    centre = float(dep[c, c])
    off = float(dep[c, c + 40])
    # the angle that off-axis pixel subtends
    f = 0.5 * RES / np.tan(np.radians(FOVY) * 0.5)
    theta = np.arctan2(40.0, f)
    rows.append((dist, centre, off, float(np.degrees(theta))))
    print("  wall at %.2f m: centre %.6f  off-axis(+40px, %.1f deg) %.6f  ratio %.6f "
          "(sec theta = %.6f)" % (dist, centre, np.degrees(theta), off,
                                  off / centre if centre else float("nan"),
                                  1.0 / np.cos(theta)))

print()
d1, c1 = rows[0][0], rows[0][1]
d2, c2 = rows[2][0], rows[2][1]
if abs(c2 - c1) > 1e-9:
    a = (d2 - d1) / (c2 - c1)
    b = d1 - a * c1
    print("  linear fit distance = %.6f * buffer + %.6f" % (a, b))
    print("  check at 1.0 m: predicted %.6f" % (a * rows[1][1] + b))
print("  buffer == metres?  ", all(abs(r[1] - r[0]) < 1e-3 for r in rows))
print("  camera-z (not ray)?", all(abs(r[2] - r[1]) < 1e-4 for r in rows))

print()
print("depth_scale sweep on the 1.0 m wall (centre pixel):")
base = None
for s in (0.25, 0.5, 1.0, 2.0):
    v = float(read(1.0, s)[c, c])
    if s == 1.0:
        base = v
    print("  depth_scale=%.2f -> %.6f" % (s, v))
if base:
    for s in (0.25, 0.5, 2.0):
        v = float(read(1.0, s)[c, c])
        print("  ratio at %.2f: %.6f" % (s, v / base))
