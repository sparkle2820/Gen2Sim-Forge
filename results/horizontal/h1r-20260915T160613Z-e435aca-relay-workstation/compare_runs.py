"""H1r: measure six CoACD artifacts per object with one environment and one code path."""
import csv, glob, hashlib, json, os, sys
HOME = os.environ["HOME"]; REPO = f"{HOME}/cwmj-horizontal"
sys.path.insert(0, f"{REPO}/pipeline"); import _modpath; _modpath.setup()
import asset_registry as AR, coacd_solid_metrics as CSM
from coacd_surface_metrics import measure_surface_hausdorff
from pathlib import Path
RWORK, RDATA = os.environ["RWORK"], os.environ["RDATA"]
rows = []
for oid in ("003_cracker_box", "024_bowl"):
    obj = Path(glob.glob(f"{RWORK}/extracted/{oid}/**/textured.obj", recursive=True)[0])
    roots = {"lxc_r1": f"{RDATA}/scratch/h1r-lxc-coacd/{oid}",
             "lxc_r2": f"{RDATA}/scratch/h1r-lxc-runs/{oid}/r2", "lxc_r3": f"{RDATA}/scratch/h1r-lxc-runs/{oid}/r3",
             "relay_r1": f"{RWORK}/coacd-runs/{oid}/r1", "relay_r2": f"{RWORK}/coacd-runs/{oid}/r2", "relay_r3": f"{RWORK}/coacd-runs/{oid}/r3"}
    for run, root in roots.items():
        row = {"object": oid, "run": run}
        try:
            idx = json.load(open(f"{root}/index.json")); rec = idx["assets"][0]
            parts = sorted(Path(root, "assets", rec["asset"]).glob("part_*.obj"))
            row.update(parts=len(parts), all_convex=all(p["convex"] for p in rec["parts"]),
                       params_sha=hashlib.sha256(json.dumps(rec["parameters"], sort_keys=True).encode()).hexdigest()[:16],
                       collision_hash=AR.collision_hash([str(p) for p in parts])[:16])
            h = measure_surface_hausdorff(obj, Path(root), scale=(1.0, 1.0, 1.0))
            row["surface_hausdorff_norm"] = round(float(h["sampled_symmetric_hausdorff_normalized"]), 6)
            try:
                s = CSM.measure_solid_coverage(obj, parts, surface_samples=8000, vertex_samples=4000, seed=0)
                row.update(solid_under=round(float(s["under_coverage_normalized"]), 6),
                           solid_over=round(float(s["over_coverage_normalized"]), 6),
                           solid_sym=round(float(s["symmetric_normalized"]), 6), solid_status="MEASURED")
            except ValueError as exc:
                row.update(solid_status="REFUSED", solid_detail=str(exc)[:160])
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}"[:200])
        rows.append(row); print(row, flush=True)
keys = sorted({k for r in rows for k in r})
with open(os.environ["RRUN"] + "/compare.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
