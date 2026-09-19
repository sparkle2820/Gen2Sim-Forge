#!/bin/bash
# Milk under the corrected weld.  The earlier milk table (w5e §3) was measured with the
# default `merge_vertices()`, so its "repaired" column and its volumes are the same
# artefact the tomato_sauce numbers had; this re-runs the seven arms that already exist.
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rlinf-train

python3 - <<'PY'
import json, pathlib
# start from the welded, conditional-repair script and swap in the milk arms
s = pathlib.Path("/root/s2_conditional_weld.py").read_text()
hy = json.load(open("/root/hy3d_milk/register.json"))["arms"]
t2 = json.load(open("/root/w5d_trellis_milk/register.json"))["arms"]
gt = ("/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/"
      "milk/textured.obj")
arms = [("benchmark", gt, 0.01)]
arms += [(t.replace("t2", "t2_"), p, sc) for t, p, sc in t2[1:]]
arms += [(t.replace("hy", "hy_"), p, sc) for t, p, sc in hy[1:]]
block = "ARMS = [\n" + "".join('    ("%s", "%s", %r),\n' % a for a in arms) + "]\n"
start = s.index("ARMS = [")
end = s.index("]\n", start) + 2
s = s[:start] + block + s[end:]
s = s.replace('OUT = Path("/root/s2_cond_weld")', 'OUT = Path("/root/s2_cond_milk_weld")')
s = s.replace('"tomato_sauce/textured.obj")', '"milk/textured.obj")')
pathlib.Path("/root/s2_conditional_milk_weld.py").write_text(s)
print("arms:", [a[0] for a in arms])
PY

rm -rf /root/s2_cond_milk_weld
python -u /root/s2_conditional_milk_weld.py 2>&1 | tail -34
echo "=== MILK WELD RERUN DONE"
