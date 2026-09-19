#!/bin/bash
# Seed3D milk arms through the same measurement, then the ten-arm table.
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rlinf-train

python3 - <<'PY'
import pathlib
r = pathlib.Path("/root/seed3d_register.py").read_text()
r = (r.replace('GEN_GLOB = "/root/seed3d_gen/tomato_sauce_seed*.glb"',
               'GEN_GLOB = "/root/seed3d_milk/milk_seed*.glb"')
       .replace('OUT = "/root/seed3d_gen/register.json"', 'OUT = "/root/seed3d_milk/register.json"')
       .replace('"tomato_sauce/textured.obj"', '"milk/textured.obj"'))
pathlib.Path("/root/seed3d_register_milk.py").write_text(r)
print("derived /root/seed3d_register_milk.py")
PY

echo "=== register Seed3D milk"
python -u /root/seed3d_register_milk.py 2>&1 | tail -6

echo; echo "=== conditional S2, ten arms, milk"
python3 - <<'PY'
import json, pathlib
s = pathlib.Path("/root/s2_conditional_milk_weld.py").read_text()
sd = json.load(open("/root/seed3d_milk/register.json"))["arms"]
start = s.index("ARMS = [")
end = s.index("]\n", start)
extra = "".join('    ("%s", "%s", %r),\n' % (t.replace("sd", "sd_"), p, sc)
                for t, p, sc in sd[1:])
s = s[:end] + extra + s[end:]
s = s.replace('OUT = Path("/root/s2_cond_milk_weld")', 'OUT = Path("/root/s2_cond_milk_all")')
pathlib.Path("/root/s2_conditional_milk_all.py").write_text(s)
print("added:", [a[0] for a in sd[1:]])
PY
rm -rf /root/s2_cond_milk_all
python -u /root/s2_conditional_milk_all.py 2>&1 | tail -20
echo "=== SEED3D MILK DONE"
