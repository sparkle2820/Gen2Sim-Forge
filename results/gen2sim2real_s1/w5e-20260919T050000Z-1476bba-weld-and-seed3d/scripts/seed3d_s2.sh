#!/bin/bash
# Seed3D arms through the identical measurement the other two generators met:
# ICP scale recovery against the LIBERO benchmark, then the conditional repair rule.
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rlinf-train

python3 - <<'PY'
import pathlib
r = pathlib.Path("/root/hy3d_register.py").read_text()
r = (r.replace('GEN_GLOB = "/root/hy3d_gen/tomato_sauce_seed*.glb"',
               'GEN_GLOB = "/root/seed3d_gen/tomato_sauce_seed*.glb"')
       .replace('OUT = "/root/hy3d_gen/register.json"', 'OUT = "/root/seed3d_gen/register.json"')
       .replace('tag = "hy"', 'tag = "sd"'))
# the Seed3D GLB duplicates vertices at UV seams; the position weld is what makes it
# read as the closed mesh it is (55462 boundary edges under the default weld, 0 here)
r = r.replace("    m.merge_vertices()\n",
              "    m.merge_vertices(merge_tex=True, merge_norm=True)\n")
pathlib.Path("/root/seed3d_register.py").write_text(r)
print("derived /root/seed3d_register.py")
PY

echo "=== register Seed3D"
python -u /root/seed3d_register.py 2>&1 | tail -6

echo; echo "=== conditional S2, all three generators, welded loader"
python3 - <<'PY'
import json, pathlib
s = pathlib.Path("/root/s2_conditional_weld.py").read_text()
sd = json.load(open("/root/seed3d_gen/register.json"))["arms"]
start = s.index("ARMS = [")
end = s.index("]\n", start)
extra = "".join('    ("%s", "%s", %r),\n' % (t.replace("sd", "sd_"), p, sc)
                for t, p, sc in sd[1:])
s = s[:end] + extra + s[end:]
s = s.replace('OUT = Path("/root/s2_cond_weld")', 'OUT = Path("/root/s2_cond_all")')
pathlib.Path("/root/s2_conditional_all.py").write_text(s)
print("arms now include:", [a[0] for a in sd[1:]])
PY
rm -rf /root/s2_cond_all
python -u /root/s2_conditional_all.py 2>&1 | tail -34
echo "=== SEED3D S2 DONE"
