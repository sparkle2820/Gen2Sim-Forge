"""Independently reproduce the audit's P1 findings against my own code.

Not taking them on faith and not re-running the auditor's scripts: each check
below is written from the finding's claim and exercises the repo's own code, so
a pass here means the defect is real in the shipped tree.

F01  geometry gate returns PASS when a key measurement failed
F03  ball-in-bowl success criterion accepts a scene with NO bowl
F04  the 3.3% flip-rate bound treats 3 repeats of one initial state as 3
     independent samples
F09  max|qpos_a - qpos_b| mixes metres and quaternion components, so 0.084
     cannot be reported as 8.4 cm
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()

from appearance_geometry_gate import (  # noqa: E402
    MIN_DEPTH_EDGE_PX, aggregate, evaluate_view, interior_depth_edges, judge)

FAILURES = []


def check(name, condition, detail):
    status = "REPRODUCED" if condition else "not reproduced"
    print("  [%s] %s\n      %s" % (status, name, detail), flush=True)
    if condition:
        FAILURES.append(name)


print("=== F01: does the geometry gate PASS a flattened-depth candidate? ===")
SIZE, LO, HI, MID = 256, 40, 216, 128
mask = np.zeros((SIZE, SIZE), bool)
mask[LO:HI, LO:HI] = True
depth = np.zeros((SIZE, SIZE), np.float32)
depth[LO:HI, LO:MID] = 0.40
depth[LO:HI, MID:HI] = 0.50
alpha = np.where(mask, 1.0, 0.0).astype(np.float32)
scale = 0.2

ref_edges = int(interior_depth_edges(depth, mask, scale).sum())
# the candidate keeps the silhouette exactly and flattens all interior depth
flat = np.where(mask, 0.45, 0.0).astype(np.float32)
v_flat = evaluate_view(alpha, flat, mask, depth, scale)
agg_flat = aggregate([v_flat] * 32)
THR = {"silhouette_iou_min": 0.90, "silhouette_edge_p95_px_max": 4.0,
       "depth_edge_p95_px_max": 6.0, "hole_alpha_p95_max": 0.30,
       "occlusion_order_agreement_min": 0.80, "depth_edge_views_min": 8}
r_flat = judge(agg_flat, THR)
check("F01 flattened interior depth still PASSes",
      r_flat["verdict"] == "PASS",
      "reference has %d interior edge px, candidate has %d; verdict=%s vacuous=%s"
      % (ref_edges, v_flat["depth_edge_px_gs"], r_flat["verdict"], r_flat["vacuous"]))

v_good = evaluate_view(alpha, depth, mask, depth, scale)
agg_mix = aggregate([v_good] * 31 + [v_flat])
r_mix = judge(agg_mix, THR)
check("F01 one bad view among 31 good is hidden by aggregation",
      r_mix["verdict"] == "PASS",
      "verdict=%s  order_min=%s  depth_edge_max=%s"
      % (r_mix["verdict"], agg_mix["occlusion_order_agreement_min"],
         agg_mix["depth_edge_p95_px_max"]))

empty = np.zeros((SIZE, SIZE), np.float32)
v_empty = evaluate_view(empty, empty, mask, depth, scale)
r_empty = judge(aggregate([v_empty] * 32), THR)
check("F01 an entirely empty candidate PASSes",
      r_empty["verdict"] == "PASS",
      "verdict=%s failures=%s vacuous=%s"
      % (r_empty["verdict"], r_empty["failures"], r_empty["vacuous"]))

print("\n=== F03: does the ball-in-bowl criterion accept a scene with no bowl? ===")
# the shipped criterion, copied verbatim from s4_protocol2.py
RIM_Z, RADIUS, CX, CY = 0.0526, 0.0559, 0.0, 0.0


def succeeded(p):
    return bool(p[2] < RIM_Z and math.hypot(p[0] - CX, p[1] - CY) < RADIUS)


# a ball resting on the FLOOR, radius 0.012 -> z = 0.012, no bowl present at all
on_floor = np.array([0.0, 0.0, 0.012])
check("F03 a ball on the bare floor counts as 'in the bowl'",
      succeeded(on_floor),
      "floor rest z=%.4f < rim %.4f and r=0 < %.4f -> succeeded()=%s"
      % (on_floor[2], RIM_Z, RADIUS, succeeded(on_floor)))
# and the script's own two sanity checks still pass with no bowl
centre_like = np.array([0.0, 0.0, 0.0116])
outside_like = np.array([RADIUS * 1.6, 0.0, 0.0116])
check("F03 both shipped sanity checks pass with no bowl",
      succeeded(centre_like) and not succeeded(outside_like),
      "centre->%s outside->%s : the sanity check discriminates on RADIUS alone, "
      "never on the bowl's presence"
      % (succeeded(centre_like), succeeded(outside_like)))

print("\n=== F04: is the 3.3%% bound valid? ===")
n_states, n_repeats = 30, 3
flat_runs = n_states * n_repeats
naive = 3.0 / flat_runs
clustered = 1.0 - 0.05 ** (1.0 / n_states)
check("F04 the reported bound is the flattened one, not the clustered one",
      abs(naive - 0.0333) < 1e-3 and clustered > 0.09,
      "flattened 3/%d = %.4f (what I published) vs clustered exact "
      "1-0.05^(1/%d) = %.4f -- %.1fx apart"
      % (flat_runs, naive, n_states, clustered, clustered / naive))
# a correlated-truth counterexample: repeats within a state agree perfectly
p_true = 0.08
p_zero = (1.0 - p_true) ** n_states
check("F04 an 8% true flip rate would still show 0/90 quite often",
      p_zero > 0.05,
      "if repeats are perfectly correlated within a state, P(observe 0 "
      "differing states | p=%.2f) = %.4f" % (p_true, p_zero))
need = math.ceil(math.log(0.05) / math.log(1 - 0.01))
print("      to push the clustered bound to 1%% needs %d independent initial "
      "states" % need)

print("\n=== F09: does max|dqpos| mix metres with quaternion components? ===")
a = np.zeros(7); a[3] = 1.0                      # identity quaternion
ang = 2 * math.asin(0.084 / 2.0) if 0.084 / 2.0 <= 1 else 0.0
b = a.copy()
b[3] = math.cos(ang / 2); b[4] = math.sin(ang / 2)
diff = float(np.abs(a - b).max())
pos = float(np.linalg.norm(a[:3] - b[:3]))
check("F09 a pure rotation produces a large 'qpos diff' with zero translation",
      diff > 0.04 and pos == 0.0,
      "max|dqpos|=%.4f while |dposition|=%.4f m (rotation %.2f deg) -- the "
      "metric cannot be read as metres" % (diff, pos, math.degrees(ang)))

print("\n" + "=" * 68)
print("reproduced %d of the audit's claims against the shipped tree:" % len(FAILURES))
for f in FAILURES:
    print("  - %s" % f)
