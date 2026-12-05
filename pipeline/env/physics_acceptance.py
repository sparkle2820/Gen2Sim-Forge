#!/usr/bin/env python3
"""Containment predicates for physics acceptance, and the hull manifest check.

An external audit reproduced the ball-into-bowl success criterion accepting a
scene with **no bowl in it at all**.  The predicate was::

    z < rim_z and hypot(x - cx, y - cy) < radius

A ball resting on the bare floor sits at z = its own radius, which is below any
bowl's rim and inside any bowl's footprint, so it scored as "in the bowl".  Both
of the experiment's own sanity checks passed with the bowl removed, because they
only ever discriminated on horizontal radius.  The negative control had no
discriminating power, which is the one thing a control is for.

The geometry alone cannot answer "is it in the container" -- the *contacts* can.
``contained_and_supported`` therefore requires four things at once:

  inside      horizontally within the container's inner radius, and the ball's
              top below the rim;
  not through the ball's bottom is at or above the container's inner floor, so a
              ball that tunnelled out is rejected;
  supported   at least one live contact with a container geom, which is what a
              bare floor cannot provide;
  settled     speed below tolerance and it stayed there, so a ball still
              skimming the rim on its way out is not counted.

Each of the four rejects one of the negative controls the work plan names: no
bowl, a single convex hull that fills the cavity (the ball rests on top, above
the rim), tunnelling through the bottom, and a momentary graze.

The predicate is a pure function of measured quantities so it can be tested
without a simulator; the caller extracts those quantities from whatever engine
it runs.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

# A resting object in MuJoCo's default units; above this it is still moving.
DEFAULT_SPEED_TOL_MPS = 1e-3
# How long the settled condition must hold, in samples the caller supplies.
DEFAULT_DWELL_SAMPLES = 50

PASS = "PASS"
FAIL = "FAIL"
ERROR = "ERROR"
#: the check does not apply to this object -- distinct from passing it.  A
#: cavity check run on a solid box scores a recess the object does not have.
NOT_APPLICABLE = "NOT_APPLICABLE"


class ContainerSpec:
    """The container's local free space, in the same frame as the probe.

    ``inner_floor_z`` is where the cavity's bottom is -- NOT the world floor.
    A probe below it has left the container through the bottom.
    """

    def __init__(self, rim_z: float, inner_radius: float, inner_floor_z: float,
                 centre_xy=(0.0, 0.0)):
        for name, value in (("rim_z", rim_z), ("inner_radius", inner_radius),
                            ("inner_floor_z", inner_floor_z)):
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("%s must be a finite number; got %r" % (name, value))
        if inner_radius <= 0.0:
            raise ValueError("inner_radius must be positive")
        if rim_z <= inner_floor_z:
            raise ValueError(
                "rim_z (%.6g) must be above inner_floor_z (%.6g); a container "
                "with no depth cannot contain anything" % (rim_z, inner_floor_z))
        self.rim_z = float(rim_z)
        self.inner_radius = float(inner_radius)
        self.inner_floor_z = float(inner_floor_z)
        self.centre_xy = (float(centre_xy[0]), float(centre_xy[1]))

    @property
    def depth(self) -> float:
        return self.rim_z - self.inner_floor_z


def contained_and_supported(position, speed_mps, touching_container,
                            container: ContainerSpec, probe_radius: float,
                            settled_samples: int,
                            speed_tol_mps: float = DEFAULT_SPEED_TOL_MPS,
                            dwell_samples: int = DEFAULT_DWELL_SAMPLES) -> dict:
    """Is the probe at rest, inside the container, held up by the container?

    Returns a verdict plus every individual condition, so a rejection says which
    one failed rather than only that something did.
    """
    x, y, z = (float(position[0]), float(position[1]), float(position[2]))
    if not all(math.isfinite(v) for v in (x, y, z, float(speed_mps))):
        return {"verdict": ERROR, "reason": "non-finite probe state",
                "conditions": {}}
    r = math.hypot(x - container.centre_xy[0], y - container.centre_xy[1])
    conditions = {
        "within_inner_radius": r + probe_radius <= container.inner_radius,
        "top_below_rim": z + probe_radius <= container.rim_z,
        "above_inner_floor": z - probe_radius >= container.inner_floor_z - 1e-6,
        "supported_by_container": bool(touching_container),
        "settled": (float(speed_mps) <= speed_tol_mps
                    and int(settled_samples) >= int(dwell_samples)),
    }
    failed = [k for k, ok in conditions.items() if not ok]
    return {
        "verdict": PASS if not failed else FAIL,
        "reason": "" if not failed else "failed: " + ", ".join(failed),
        "conditions": conditions,
        "measured": {"horizontal_offset_m": r, "z_m": z,
                     "speed_mps": float(speed_mps),
                     "settled_samples": int(settled_samples)},
    }


def hull_manifest(paths, expect_at_least: int = 1) -> dict:
    """Validate a convex-decomposition part list before anything simulates it.

    The audit's counterexample fed an EMPTY part list: the MJCF still loaded,
    the scene simply had no container, and the experiment reported success
    rates.  An empty or short manifest is an error here, not a scene.
    """
    resolved = [Path(p) for p in paths]
    if len(resolved) < int(expect_at_least):
        return {"verdict": ERROR,
                "reason": "expected at least %d hull part(s), found %d"
                          % (expect_at_least, len(resolved)),
                "parts": []}
    parts, missing = [], []
    for path in resolved:
        if not path.is_file():
            missing.append(str(path))
            continue
        data = path.read_bytes()
        if not data.strip():
            missing.append("%s (empty file)" % path)
            continue
        parts.append({"path": str(path), "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest()})
    if missing:
        return {"verdict": ERROR,
                "reason": "unreadable or empty hull part(s): " + "; ".join(missing),
                "parts": parts}
    return {"verdict": PASS, "reason": "", "parts": parts,
            "part_count": len(parts)}


def summarise(results) -> dict:
    """Roll per-case verdicts into one, and into a process exit code.

    The S2 smoke script printed FAIL and exited 0, so a failing acceptance run
    looked like a successful command to anything reading exit codes.
    """
    counts = {PASS: 0, FAIL: 0, ERROR: 0}
    for r in results:
        counts[r.get("verdict", ERROR)] = counts.get(r.get("verdict", ERROR), 0) + 1
    if counts[ERROR]:
        verdict = ERROR
    elif counts[FAIL]:
        verdict = FAIL
    else:
        verdict = PASS
    return {"verdict": verdict, "counts": counts,
            "exit_code": 0 if verdict == PASS else 1}


# --- grasp and stability predicates ----------------------------------------
#
# Dropping an object and watching it settle says the collider is not broken.
# It does not say the collider can be USED.  A shell whose hulls are too coarse
# at the rim, or whose friction never made it into the MJCF, lands perfectly
# well and cannot be picked up -- and picking things up is what these assets
# exist for.  `流程手册` S2.7 lists grasping alongside dropping for exactly
# that reason.
#
# Four conditions, each rejecting a different way a grasp can be fake:
#
#   lifted        the object rose with the hand rather than staying behind;
#   pinched       it touches at least two distinct finger geoms, so it is held
#                 rather than merely resting on one of them;
#   held          it did not slide out of the hand while being carried;
#   intact        no finger tunnelled into it.
#
# A test asserts that each negative trips its own condition, because a
# predicate that rejects everything for one reason proves nothing.

DEFAULT_SLIP_TOL_M = 0.01
DEFAULT_LIFT_FRACTION = 0.6
# Persistent interpenetration while carrying, in metres -- the same tolerance
# the drop test uses.  An earlier draft defaulted this to the SPEED tolerance,
# which happens to be the same number and means something else entirely.
DEFAULT_PENETRATION_TOL_M = 1e-3


def grasp_outcome(object_rise_m, hand_lift_m, distinct_finger_contacts,
                  slip_m, penetration_m,
                  lift_fraction: float = DEFAULT_LIFT_FRACTION,
                  slip_tol_m: float = DEFAULT_SLIP_TOL_M,
                  penetration_tol_m: float = DEFAULT_PENETRATION_TOL_M) -> dict:
    """Did the hand actually pick the object up and keep it?

    ``penetration_m`` is the deepest (most negative) contact distance seen while
    carrying; it is compared against a tolerance in the same units as
    ``contained_and_supported`` uses.
    """
    values = (float(object_rise_m), float(hand_lift_m), float(slip_m),
              float(penetration_m))
    if not all(math.isfinite(v) for v in values):
        return {"verdict": ERROR, "reason": "non-finite grasp measurements",
                "conditions": {}}
    if float(hand_lift_m) <= 0.0:
        return {"verdict": ERROR, "reason": "hand_lift_m must be positive",
                "conditions": {}}
    conditions = {
        "lifted": float(object_rise_m) >= float(lift_fraction) * float(hand_lift_m),
        "pinched": int(distinct_finger_contacts) >= 2,
        "held": abs(float(slip_m)) <= float(slip_tol_m),
        "intact": abs(float(penetration_m)) <= float(penetration_tol_m),
    }
    failed = [k for k, ok in conditions.items() if not ok]
    return {
        "verdict": PASS if not failed else FAIL,
        "reason": "" if not failed else "failed: " + ", ".join(failed),
        "conditions": conditions,
        "measured": {"object_rise_m": float(object_rise_m),
                     "hand_lift_m": float(hand_lift_m),
                     "distinct_finger_contacts": int(distinct_finger_contacts),
                     "slip_m": float(slip_m),
                     "penetration_m": float(penetration_m)},
    }


def rotational_stability(initial_quats, final_speeds, penetrations,
                         finite_flags, speed_tol_mps: float = DEFAULT_SPEED_TOL_MPS,
                         penetration_tol_m: float = 1e-3) -> dict:
    """Does the object come to rest from every orientation it is dropped in?

    One resting pose proves the collider works for one resting pose.  A hull set
    that is fine on its base and degenerate on its rim shows up only when the
    object lands on the rim.
    """
    n = len(initial_quats)
    if n == 0:
        return {"verdict": ERROR, "reason": "no orientations given"}
    bad = []
    for i in range(n):
        if not finite_flags[i]:
            bad.append("orientation %d produced non-finite state" % i)
        elif float(final_speeds[i]) > speed_tol_mps:
            bad.append("orientation %d still moving at %.4g m/s"
                       % (i, float(final_speeds[i])))
        elif abs(float(penetrations[i])) > penetration_tol_m:
            bad.append("orientation %d penetrates %.4g m"
                       % (i, abs(float(penetrations[i]))))
    return {"verdict": PASS if not bad else FAIL,
            "orientations": n, "failures": bad,
            "reason": "" if not bad else "; ".join(bad[:3])}


def cavity_depth_error(probe_rest_z_m, probe_radius_m, expected_inner_floor_z_m,
                       tolerance_m: float) -> dict:
    """How far off is the cavity's effective floor from the geometry's?

    The single-hull negative in the S2 smoke test showed the cavity being FILLED
    is detectable.  This asks the quantitative version: a decomposition can keep
    the cavity open and still put its bottom in the wrong place, which a probe
    resting too high reveals and a binary containment check does not.
    """
    for name, value in (("probe_rest_z_m", probe_rest_z_m),
                        ("expected_inner_floor_z_m", expected_inner_floor_z_m)):
        if not math.isfinite(float(value)):
            return {"verdict": ERROR, "reason": "%s is not finite" % name}
    effective = float(probe_rest_z_m) - float(probe_radius_m)
    error = effective - float(expected_inner_floor_z_m)
    ok = abs(error) <= float(tolerance_m)
    return {"verdict": PASS if ok else FAIL,
            "effective_floor_z_m": effective,
            "expected_inner_floor_z_m": float(expected_inner_floor_z_m),
            "error_m": error, "tolerance_m": float(tolerance_m),
            "reason": "" if ok else (
                "cavity floor is %+.4f m from the geometry's; the hulls %s"
                % (error, "intrude into the cavity" if error > 0
                   else "sit below the surface"))}


def cavity_floor_z(vertices, faces, *, axis_xy=None) -> dict:
    """Where the *cavity's* floor is, for ``cavity_depth_error``'s third argument.

    The obvious rule -- a low percentile of the z of the vertices near the
    vertical axis -- silently measures the wrong surface on anything open at the
    top, because the object's UNDERSIDE is near the axis too.  On A07 (a bowl)
    it put the "inner floor" 1.09 mm above the outer floor when the cavity's
    floor is at 7.80 mm.  Fed to ``cavity_depth_error`` that made the check
    report **+6.81 mm of error against the exact visual mesh**, against a 3.3 mm
    tolerance: every decomposition failed, a perfect one included, and the
    number was read as a defect in the asset.

    Taking a HIGH percentile instead does not fix it.  A bowl's wall flares
    outward, so near-axis vertices at radius r sit at height ~r and the answer
    just tracks whatever neighbourhood radius was chosen.  No percentile of a
    vertex cloud defines this quantity.

    What defines it is the ray: come down the vertical axis and the first
    surface hit IS the bottom of the cavity.  This intersects that ray with the
    triangles exactly (a vertical ray reduces to a point-in-triangle test in xy
    plus one barycentric interpolation for z), and returns the highest hit.

    ``rim_z`` and ``depth`` are returned alongside so a caller can tell a
    cavity from a closed lid: a closed object's highest axis hit IS its top, so
    ``depth`` comes back at or near zero and the cavity check does not apply.
    """
    import numpy as np

    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        return {"verdict": ERROR, "reason": "vertices must be a non-empty (N,3) array"}
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
        return {"verdict": ERROR, "reason": "faces must be a non-empty (M,3) array"}
    if not np.isfinite(v).all():
        return {"verdict": ERROR, "reason": "vertices contain non-finite values"}
    if int(f.max()) >= len(v) or int(f.min()) < 0:
        return {"verdict": ERROR, "reason": "faces index vertices that do not exist"}

    lo, hi = v.min(axis=0), v.max(axis=0)
    if axis_xy is None:
        # NOT the bounding-box centre: an appendage drags it off the cavity.
        # A04 is a mug whose handle stretches x to 130.7 mm while the cup is
        # about 96 mm across, so the box centre sits ~17 mm off the cup's axis
        # and the ray goes down the WALL.  The rim does not move: take the xy
        # centroid of the vertices in the top 5% of the height instead.
        rim = v[v[:, 2] >= hi[2] - 0.05 * (hi[2] - lo[2])]
        if len(rim) == 0:
            rim = v
        axis_xy = (float(rim[:, 0].mean()), float(rim[:, 1].mean()))
    px, py = float(axis_xy[0]), float(axis_xy[1])

    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    # signed areas of the three sub-triangles, in xy
    def cross(p, q, r):
        return ((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    total = cross(a, b, c)
    nz = np.abs(total) > 1e-15            # skip triangles seen edge-on
    p = np.array([px, py, 0.0])
    w0 = cross(b[nz], c[nz], p)
    w1 = cross(c[nz], a[nz], p)
    w2 = cross(a[nz], b[nz], p)
    t = total[nz]
    u, w, s = w0 / t, w1 / t, w2 / t
    inside = (u >= -1e-9) & (w >= -1e-9) & (s >= -1e-9)
    if not inside.any():
        return {"verdict": ERROR,
                "reason": "the vertical axis at (%.4g, %.4g) misses the mesh"
                          % (px, py)}
    zs = (u[inside] * a[nz][inside][:, 2] + w[inside] * b[nz][inside][:, 2]
          + s[inside] * c[nz][inside][:, 2])
    floor_z = float(zs.max())
    rim_z = float(hi[2])
    return {"verdict": PASS, "inner_floor_z": floor_z, "rim_z": rim_z,
            "underside_z": float(zs.min()), "depth": rim_z - floor_z,
            "axis_hits": int(inside.sum()), "axis_xy": (px, py), "reason": ""}
