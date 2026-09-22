#!/bin/bash
# C10：原几何 + 原贴图 + **选择性平面化的碰撞体**。
# 与 C2（全 mesh 凸包 66.7%）和 C9（全换 OBB 63.3%）构成三点对照，
# 唯一差别是「只把本来就是长方体的那 14% 换成精确 OBB」。
set -u
pkill -9 -f "[l]ibero_collision.py" 2>/dev/null; sleep 2
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export MUJOCO_GL=osmesa ALLOW_MT=1 OMP_NUM_THREADS=8
python /root/libero_swap.py restore >/dev/null
LOG=/root/c10_build_$(date +%Y%m%d_%H%M%S).log
echo "log: $LOG"
python -u - > "$LOG" 2>&1 <<'PY'
import os, sys, tempfile, shutil
import numpy as np, trimesh
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir
from normal_entropy2 import visual_mesh
import coacd

THRESH = 0.85
total_box = total_hull = 0
for name in CATS:
    d = object_dir(name)
    xml = os.path.join(d, name + ".xml")
    if not os.path.exists(xml):
        continue
    vis = visual_mesh(name)
    if vis is None:
        print(f"{name}: 无视觉网格，跳过"); continue
    vis.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=0.05, seed=0, real_metric=False, merge=True,
                            max_convex_hull=42, mcts_max_depth=5, mcts_nodes=40,
                            mcts_iterations=250, pca=True,
                            preprocess_resolution=50, resolution=2000)
    outdir = os.path.join(d, "collision_sel"); os.makedirs(outdir, exist_ok=True)
    tree = ET.parse(xml); root = tree.getroot()
    asset = root.find("asset")
    for m in list(asset.findall("mesh")):
        if (m.get("name") or "").startswith(name + "_sel_"):
            asset.remove(m)
    proto = None; n_removed = 0
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("group") == "0":
                proto = proto or dict(g.attrib); body.remove(g); n_removed += 1
    if proto is None:
        print(f"{name}: 无 group=0，跳过"); continue
    target = None
    for body in root.iter("body"):
        if any(x.get("group") == "1" for x in body.findall("geom")):
            target = body; break
    if target is None:
        print(f"{name}: 无承载 body，跳过"); continue
    keep = {k: proto[k] for k in ("solimp","solref","density","friction") if k in proto}
    n_box = n_mesh = 0
    for i, (V, F) in enumerate(parts):
        h = trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
        try:
            ob = h.bounding_box_oriented
            r = abs(h.volume) / max(abs(ob.volume), 1e-12)
        except Exception:
            r = 0.0
        a = dict(keep); a.update({"group": "0", "rgba": "0.8 0.8 0.8 0.0"})
        if r >= THRESH:
            T = np.asarray(ob.primitive.transform, float)
            ext = np.asarray(ob.primitive.extents, float) / 2.0
            from trimesh.transformations import quaternion_from_matrix
            q = quaternion_from_matrix(T)
            a.update({"type": "box",
                      "size": " ".join(f"{v:.6f}" for v in ext),
                      "pos": " ".join(f"{v:.6f}" for v in T[:3, 3]),
                      "quat": " ".join(f"{v:.6f}" for v in q)})
            n_box += 1
        else:
            nm = f"{name}_sel_{i}"
            h.export(os.path.join(outdir, nm + ".obj"))
            ET.SubElement(asset, "mesh", {"name": nm,
                                          "file": f"collision_sel/{nm}.obj",
                                          "scale": "1 1 1"})
            a.update({"type": "mesh", "mesh": nm})
            n_mesh += 1
        ET.SubElement(target, "geom", a)
    tree.write(xml, encoding="utf-8", xml_declaration=True)
    total_box += n_box; total_hull += n_mesh
    print(f"{name:20s} {len(parts):3d} 块 → box {n_box:3d} / mesh {n_mesh:3d}，"
          f"删除原碰撞 {n_removed}", flush=True)
print(f"\n合计 box {total_box} / mesh {total_hull}")
PY
grep -E "块 → box|合计|跳过" "$LOG"
echo "=== 质量钉回"; python /root/preserve_mass.py 2>&1 | tail -2
echo "=== 加载自检"; python /root/mj_load_check.py 2>&1 | tail -2
