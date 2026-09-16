"""Do the stray components reach outside the object, and does CoACD notice?

The generated repair left 281 stray components holding 0.105% of the volume --
negligible as mass. But one of them spans 70.54 mm, close to the can's own
height, so it is a thin sheet floating somewhere. CoACD returned a SINGLE convex
hull for this asset, and a convex hull encloses everything it is given: a stray
outside the object's surface would inflate the collision geometry while
contributing almost no mass, which is the kind of error that shows up as a
gripper touching air.

So: where do the strays sit relative to the main component, and does the hull
change when they are dropped?
"""
import json, subprocess, sys, time
from pathlib import Path

import numpy as np
import trimesh

OUT = Path("/root/w5_components")
rows = []
for tag, src in (("benchmark", "/root/w5_phys/benchmark/canonical.obj"),
                 ("generated", "/root/w5_phys/generated/canonical.obj")):
    m = trimesh.load(src, process=False, force="mesh")
    parts = sorted(m.split(only_watertight=False),
                   key=lambda p: abs(p.volume), reverse=True)
    main = parts[0]
    lo, hi = main.bounds
    outside = []
    for p in parts[1:]:
        plo, phi = p.bounds
        # how far this component reaches beyond the main component's box
        over = float(max(np.max(plo - hi), np.max(lo - phi), 0.0))
        outside.append(over)
    outside = np.array(outside) if outside else np.zeros(1)
    print("%-10s %d strays; %d reach outside the main component's box, "
          "worst by %.2f mm"
          % (tag, len(parts) - 1, int((outside > 1e-9).sum()),
             float(outside.max()) * 1000), flush=True)
    print("    main bbox %s mm   full bbox %s mm"
          % ([round(float(v) * 1000, 1) for v in (hi - lo)],
             [round(float(v) * 1000, 1) for v in (m.bounds[1] - m.bounds[0])]),
          flush=True)

    p_main = OUT / ("%s_main.ply" % tag)
    main.export(p_main)
    hulls = {}
    for label, mesh_path in (("with_strays", src), ("main_only", str(p_main))):
        root = OUT / ("coacd_%s_%s" % (tag, label))
        t = time.perf_counter()
        res = subprocess.run(
            [sys.executable, "/root/a07_testrepo/pipeline/assets/coacd_asset_pipeline.py",
             "--input", str(mesh_path), "--output-root", str(root),
             "--threshold", "0.02", "--real-metric", "--no-merge"],
            capture_output=True, text=True)
        secs = time.perf_counter() - t
        if res.returncode != 0:
            print("    %s coacd FAILED: %s" % (label, (res.stderr or "")[-200:]), flush=True)
            continue
        hs = sorted(root.rglob("part_*.obj"))
        vol, ext = 0.0, np.zeros(3)
        allv = []
        for h in hs:
            hm = trimesh.load(h, process=False, force="mesh")
            vol += abs(hm.volume)
            allv.append(hm.vertices)
        allv = np.vstack(allv)
        ext = allv.max(axis=0) - allv.min(axis=0)
        hulls[label] = {"hulls": len(hs), "seconds": round(secs, 1),
                        "hull_volume_cm3": float(vol * 1e6),
                        "hull_extents_mm": [float(v) * 1000 for v in ext]}
        print("    %-12s %d hulls  %.2f cm^3  extents %s mm  (%.1fs)"
              % (label, len(hs), vol * 1e6,
                 [round(float(v) * 1000, 1) for v in ext], secs), flush=True)
    if len(hulls) == 2:
        a, b = hulls["with_strays"], hulls["main_only"]
        dv = 100 * (a["hull_volume_cm3"] - b["hull_volume_cm3"]) / b["hull_volume_cm3"]
        de = [x - y for x, y in zip(a["hull_extents_mm"], b["hull_extents_mm"])]
        print("    strays inflate the collision hull by %+.2f%% in volume, "
              "%s mm in extent" % (dv, [round(v, 2) for v in de]), flush=True)
    rows.append({"tag": tag, "strays": len(parts) - 1,
                 "strays_outside_main_box": int((outside > 1e-9).sum()),
                 "worst_outside_mm": float(outside.max()) * 1000,
                 "hulls": hulls})
    print(flush=True)
Path(OUT / "stray_effect.json").write_text(json.dumps(rows, indent=1))
print("wrote", OUT / "stray_effect.json")
