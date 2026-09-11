"""Freeze the geometry gate's thresholds and prove they produce the intended verdicts.

Rule, fixed before the numbers were read: each threshold sits at the midpoint
between the positive control and the 2 mm rigid-offset negative -- the stated
requirement.  Thresholds are NOT loosened to make a current artifact pass.
Where a metric does not separate the two monotonically it is not gated, and the
reason is recorded rather than papered over with a wider threshold.

Decisions this run records:

  G1 silhouette IoU        GATED, per asset, midpoint rule.
  G1 silhouette chamfer    GATED as a GROSS-FAILURE check only (2x the
                           positive's worst view).  It does not separate a 2 mm
                           offset: on A01 the 2 mm negative scores BETTER than
                           the positive (39.4 vs 47.0 px), so using it as a
                           misalignment gate would be reading noise.
  G2 depth-edge            REPORT ONLY.  The directed form is maximised by
                           noise -- the worse frozen-72 artifact beats the dense
                           one on all three assets (A04 10.0 vs 49.4) because a
                           noisier GS covers every real edge by accident.  The
                           symmetric form's cross-view MEAN does order them
                           correctly (12.05 vs 16.89) but moves only ~8% under a
                           2 mm offset, and its worst-case is still dominated by
                           single views.  Precedent for report-don't-gate is in
                           stage1b_texturing: a metric calibrated for one
                           population is not a gate for another.
  G3a hole alpha           GATED on A04, the only pilot asset with a through
                           hole.  VACUOUS on A01/A07 by construction.
  G3b occlusion ordering   GATED, per asset.  This is the misalignment gate:
                           it separates 2 mm cleanly on every asset that has
                           interior structure to measure.
"""
import json
from pathlib import Path

import sys

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
from appearance_geometry_gate import judge  # noqa: E402

CAL = json.loads(Path("/root/geom_gate/calibration.json").read_text())
REQUIREMENT = "N_shift_2mm"


def midpoint(pos, neg):
    return round((pos + neg) / 2.0, 4)


thresholds = {}
for asset, v in CAL.items():
    p = v["conditions"]["P_dense"]
    n = v["conditions"][REQUIREMENT]
    t = {
        "silhouette_iou_min": midpoint(p["silhouette_iou_min"], n["silhouette_iou_min"]),
        # gross-failure only; see module docstring
        "silhouette_edge_p95_px_max": round(2.0 * p["silhouette_edge_p95_px_max"], 1),
        "occlusion_order_agreement_min": midpoint(
            p["occlusion_order_agreement_min"], n["occlusion_order_agreement_min"]),
        # never binds: G2 is report-only, so its limit is set beyond any observed value
        "depth_edge_p95_px_max": float("inf"),
        "depth_edge_views_min": 8,
    }
    if p["views_with_holes"] > 0:
        t["hole_alpha_p95_max"] = midpoint(p["hole_alpha_p95_max"], n["hole_alpha_p95_max"])
    else:
        t["hole_alpha_p95_max"] = float("inf")
    thresholds[asset] = t

print("=== frozen thresholds (midpoint of P_dense and %s) ===" % REQUIREMENT)
for asset, t in thresholds.items():
    print("  %s  iou>=%.4f  sil_p95<=%.1f  order>=%.4f  hole_a95<=%s" % (
        asset, t["silhouette_iou_min"], t["silhouette_edge_p95_px_max"],
        t["occlusion_order_agreement_min"],
        ("%.4f" % t["hole_alpha_p95_max"]) if t["hole_alpha_p95_max"] != float("inf")
        else "n/a (no hole)"))

print("\n=== verdicts ===")
verdicts = {}
for asset, v in CAL.items():
    print("--- %s ---" % asset)
    verdicts[asset] = {}
    for name, agg in v["conditions"].items():
        r = judge(agg, thresholds[asset])
        verdicts[asset][name] = r
        tag = r["verdict"]
        # The gate promises 2 mm.  A sub-requirement perturbation passing is
        # correct behaviour, not a miss -- only the positive and the conditions
        # at or beyond the requirement carry an expectation.
        if name.startswith("P_"):
            note = "  " if tag == "PASS" else "<-- POSITIVE REJECTED"
        elif name in ("N_frozen72", "N_shift_2mm", "N_shift_5mm"):
            note = "  " if tag == "FAIL" else "<-- REQUIREMENT MISSED"
        else:
            note = "  " if tag == "FAIL" else "(below requirement)"
        print("  %-16s %-4s %-62s %s" % (
            name, tag, ("; ".join(r["failures"])[:62] or "-"), note))

Path("/root/geom_gate/gates_geometry.json").write_text(json.dumps({
    "schema": "stage1a_geometry_gates_v1",
    "frozen_at": "BEFORE_ANY_GENERATION_OUTPUT",
    "generator_status": "NOT_RUN",
    "requirement": "reject a %s rigid offset of the rendering face" % "2 mm",
    "rule": "each gated threshold is the midpoint between P_dense and N_shift_2mm",
    "report_only": {
        "depth_edge_p95_px": "directed form is maximised by noise; symmetric "
                             "cross-view mean orders correctly but moves ~8% at "
                             "2 mm and its worst case is single-view dominated",
        "silhouette_edge_p95_px": "gated only as a gross-failure check; it does "
                                  "not separate 2 mm (on A01 the negative scores "
                                  "better than the positive)",
    },
    "thresholds_per_asset": thresholds,
    "calibration": {a: {"P_dense": v["conditions"]["P_dense"],
                        "N_shift_2mm": v["conditions"]["N_shift_2mm"],
                        "N_frozen72": v["conditions"]["N_frozen72"]}
                    for a, v in CAL.items()},
    "verdicts": {a: {n: r["verdict"] for n, r in d.items()} for a, d in verdicts.items()},
}, indent=2, default=str))
print("\nwrote /root/geom_gate/gates_geometry.json")
