"""Did the policy really see different pixels, and only where it should?

At the reset state both arms hold the identical physics state, so the two
frames differ by exactly one thing: whether the cream cheese box was drawn by
LIBERO's mesh or by A01's rendering face.  If the difference is localised on
that box, the swap did what it claims.  If it is spread over the frame, the
two arms are not comparable and every later success rate would be measured on
two different scenes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RUN = Path("/root/w3_run")
OUT = Path("/root/w3_run/compare")
OUT.mkdir(exist_ok=True)
align = json.loads(Path("/root/w3_probe/w3_align.json").read_text())
report = {}

for role, cam in (("main", "agentview"), ("wrist", "robot0_eye_in_hand")):
    a = np.asarray(Image.open(RUN / "native_smoke_frames" / ("%s_0000.png" % role)),
                   dtype=np.int16)
    b = np.asarray(Image.open(RUN / "smoke_frames" / ("%s_0000.png" % role)),
                   dtype=np.int16)
    if a.shape != b.shape:
        raise SystemExit("frame shapes differ: %s vs %s" % (a.shape, b.shape))
    diff = np.abs(a - b).max(axis=-1)
    changed = diff > 8
    h, w = changed.shape
    ys, xs = np.nonzero(changed)
    box = ([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
           if changed.any() else None)
    # what the probe measured the object's own silhouette to be, same camera
    expected = align["cameras"][cam]["native_pixels"]
    row = {"changed_px": int(changed.sum()),
           "changed_fraction": float(changed.mean()),
           "bbox_xyxy": box,
           "object_silhouette_px_from_probe": expected,
           "ratio_to_object_silhouette": (float(changed.sum()) / expected
                                          if expected else None),
           "max_abs_diff": int(diff.max())}
    report[role] = row
    print("=== %s (%s) ===" % (role, cam))
    print("  pixels that changed: %d of %d (%.2f%% of the frame)" % (
        row["changed_px"], h * w, 100 * row["changed_fraction"]))
    print("  bounding box of the change: %s" % box)
    print("  the object's own silhouette measured %d px -> ratio %.2f" % (
        expected, row["ratio_to_object_silhouette"] or -1))

    panel = np.concatenate([
        np.asarray(Image.open(RUN / "native_smoke_frames" / ("%s_0000.png" % role))),
        np.asarray(Image.open(RUN / "smoke_frames" / ("%s_0000.png" % role))),
        np.stack([(changed * 255).astype(np.uint8)] * 3, axis=-1)], axis=1)
    Image.fromarray(panel).save(OUT / ("diff_%s.png" % role))
    print("  wrote diff_%s.png (native | gsplat | changed mask)" % role)
    print()

(OUT / "frame_diff.json").write_text(json.dumps(report, indent=1))
print("wrote", OUT / "frame_diff.json")
