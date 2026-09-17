import sys, os
"""Render ground truth for the dense training set.

CPU MuJoCo on purpose: the fit is evaluated against the frozen CPU-rendered test
split, and the MJWarp comparison measured earlier puts a masked MAE of 10.2/255
between the two renderers with no brightness bias -- training on MJWarp pixels
while scoring against CPU pixels would inject that difference straight into the
result.  Same renderer on both sides, or the number means nothing.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline")
sys.path.insert(0, "/root/ConvexWarp-MJ/pipeline/appearance")
import _modpath  # noqa: F401
_modpath.setup()
import stage1a_conditioning as cond  # noqa: E402
import mujoco  # noqa: E402

RUN = Path(os.environ.get("S3_RUN", "/root/w5_appearance/run"))
conv = cond.measure_mujoco_depth_convention()
print("depth convention:", conv)

for asset in (sys.argv[1],):
    prov = json.loads((RUN / "canonical_asset" / asset / "provenance.json").read_text())
    centre = 0.5 * (np.array(prov["bbox_min_m"], float) + np.array(prov["bbox_max_m"], float))
    cams = json.loads((RUN / ("camera_traindense_%s.json" % asset)).read_text())["cameras"]
    report = json.loads((RUN / "import_report.json").read_text())
    info = {r["asset_id"]: r for r in report["assets"]}[asset]
    # A01/A04 were imported on another box, so their recorded MJCF path is
    # that machine's; the tree is mirrored here under /root.
    mjcf = Path(info["mjcf_used"].replace("/home/sparkle1128/", "/root/"))
    if not mjcf.exists():
        raise FileNotFoundError(mjcf)

    out = RUN / "conditioning_dense" / asset / "orig"
    out.mkdir(parents=True, exist_ok=True)
    xml_path = out / "model.xml"
    cond.make_condition_xml(mjcf, "orig", cams, xml_path,
                            base_body_name=prov.get("base_body_name"))
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    mask_ids = [g for g in range(model.ngeom)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    t0 = time.time()
    cond.render_condition(xml_path, cams, out, mask_ids, conv, centre)
    print("%s: %d views in %.1f s -> %s" % (asset, len(cams), time.time() - t0, out))
