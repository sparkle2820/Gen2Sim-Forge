"""Margins of the v2 gate: how far each verdict sits from its threshold."""
import json
import sys
from pathlib import Path

E = Path(sys.argv[1])
G = json.loads((E / "gates_geometry_v2.json").read_text())
S = json.loads((E / "f06_scores_v2.json").read_text())
TIERS = [("silhouette_iou_min", "silhouette_iou_min", "below"),
         ("silhouette_iou_mean_min", "silhouette_iou_mean", "below"),
         ("occlusion_order_agreement_min", "occlusion_order_agreement_min", "below"),
         ("occlusion_order_agreement_mean_min", "occlusion_order_agreement_mean", "below"),
         ("hole_alpha_p95_max", "hole_alpha_p95_max", "above"),
         ("hole_alpha_p95_mean_max", "hole_alpha_p95_mean", "above"),
         ("silhouette_edge_p95_px_max", "silhouette_edge_p95_px_max", "above")]


def margin(val, lim, worse):
    if val is None or lim in (None, "inf"):
        return None
    return (val - lim) if worse == "below" else (lim - val)


rows = {}
for asset, thr in G["thresholds_per_asset"].items():
    rows[asset] = {}
    for split in ("development", "acceptance"):
        rows[asset][split] = {}
        for cond, agg in S[split][asset].items():
            m = {}
            for tkey, akey, worse in TIERS:
                if tkey not in thr:
                    continue
                m[tkey] = margin(agg.get(akey), thr[tkey], worse)
            rows[asset][split][cond] = m
(E / "f06_margins.json").write_text(json.dumps(rows, indent=1))

print("positive margins (value - threshold; negative = would fail), per tier")
for asset, thr in G["thresholds_per_asset"].items():
    for split in ("development", "acceptance"):
        m = rows[asset][split]["P_dense"]
        print("  %s %-12s " % (asset, split) + "  ".join(
            "%s %+.4f" % (k.replace("silhouette_", "sil_").replace(
                "occlusion_order_agreement", "order").replace("hole_alpha_p95", "hole"), v)
            for k, v in m.items() if v is not None))
print()
print("tightest margin among 2 mm negatives on acceptance (most negative tier = the catch)")
for asset in G["thresholds_per_asset"]:
    for cond, m in rows[asset]["acceptance"].items():
        if not (cond.startswith("N_shift_") and cond.endswith("_2mm")):
            continue
        best = min(((v, k) for k, v in m.items() if v is not None))
        print("  %s %-18s caught by %-36s margin %+.4f" % (asset, cond, best[1], best[0]))
print()
print("rotation and frozen72 on acceptance")
for asset in G["thresholds_per_asset"]:
    for cond in ("N_rot_x_2deg", "N_rot_y_2deg", "N_frozen72"):
        m = rows[asset]["acceptance"][cond]
        best = min(((v, k) for k, v in m.items() if v is not None))
        print("  %s %-14s %-5s tightest %-36s %+.4f" % (
            asset, cond, G["verdicts"]["acceptance"][asset][cond], best[1], best[0]))
