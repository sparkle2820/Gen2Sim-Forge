"""Control: two runs of the SAME arm, same seed, same reset.

The native-vs-gsplat diff showed a second changed region away from the swapped
object.  Two explanations fit that picture and they have opposite consequences:
the rendering face leaked somewhere it should not, or MJWarp's renderer is not
bit-reproducible and some of the difference belongs to neither arm.  Running
the native arm twice separates them -- whatever differs here differs for
reasons that have nothing to do with the object swap.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

RUN = Path("/root/w3_run")
OUT = RUN / "compare"
OUT.mkdir(exist_ok=True)
pairs = {"native_vs_native": ("native_smoke_frames", "native_ctrl_frames"),
         "native_vs_gsplat": ("native_smoke_frames", "smoke_frames")}
report = {}
for label, (a_dir, b_dir) in pairs.items():
    report[label] = {}
    print("=== %s ===" % label)
    for role in ("main", "wrist"):
        a = np.asarray(Image.open(RUN / a_dir / ("%s_0000.png" % role)), np.int16)
        b = np.asarray(Image.open(RUN / b_dir / ("%s_0000.png" % role)), np.int16)
        diff = np.abs(a - b).max(axis=-1)
        rows = {}
        for thr in (0, 8, 32):
            m = diff > thr
            ys, xs = np.nonzero(m)
            rows["thr_%d" % thr] = {
                "changed_px": int(m.sum()),
                "bbox": ([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                         if m.any() else None)}
        rows["max_abs_diff"] = int(diff.max())
        rows["mean_abs_diff"] = float(np.abs(a - b).mean())
        report[label][role] = rows
        print("  %-6s max|d| %3d  mean|d| %.4f  changed: >0 %5d  >8 %5d  >32 %5d" % (
            role, rows["max_abs_diff"], rows["mean_abs_diff"],
            rows["thr_0"]["changed_px"], rows["thr_8"]["changed_px"],
            rows["thr_32"]["changed_px"]))
        print("         bbox at >8: %s" % rows["thr_8"]["bbox"])
    print()

(OUT / "repro.json").write_text(json.dumps(report, indent=1))
print("wrote", OUT / "repro.json")
