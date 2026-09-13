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
