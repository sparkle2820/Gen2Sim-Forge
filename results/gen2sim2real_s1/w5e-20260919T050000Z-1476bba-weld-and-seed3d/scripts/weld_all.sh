#!/bin/bash
# Re-measure every generator under the SAME welding rule.
#
# Why: the Seed3D asset reported 55462 boundary edges under `merge_vertices()` and zero
# under a weld that also merges across texture/normal splits -- i.e. they were UV seams,
# vertex duplication at identical coordinates, not holes.  Every earlier number in this
# comparison used the weaker weld, so TRELLIS.2's 332718 boundary edges may be inflated
# the same way and the whole ranking has to be re-derived on equal terms.
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rlinf-train
python - <<'PY'
import glob
import numpy as np
import trimesh

FILES = ([("seed3d", "/root/seed3d_tomato_seed42.glb")]
         + [("hunyuan3d", p) for p in sorted(glob.glob("/root/hy3d_gen/tomato_sauce_seed*.glb"))]
         + [("trellis2", p) for p in sorted(glob.glob("/root/w5_gen/tomato_sauce_seed*.glb"))])

def stats(mesh):
    _, c = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return (len(mesh.vertices), len(mesh.faces), mesh.is_watertight, mesh.euler_number,
            int((c == 1).sum()), int((c > 2).sum()))

print("%-10s %-30s %18s %18s" % ("family", "file", "merge_vertices()", "weld tex+norm"))
for fam, p in FILES:
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max(g, key=lambda x: len(x.faces))
    a = m.copy(); a.merge_vertices()
    b = m.copy(); b.merge_vertices(merge_tex=True, merge_norm=True)
    sa, sb = stats(a), stats(b)
    print("%-10s %-30s  wt=%-5s euler %7d boundary %7d | wt=%-5s euler %7d boundary %7d  V %d->%d"
          % (fam, p.rsplit("/", 1)[-1], sa[2], sa[3], sa[4], sb[2], sb[3], sb[4], sa[0], sb[0]),
          flush=True)
PY
