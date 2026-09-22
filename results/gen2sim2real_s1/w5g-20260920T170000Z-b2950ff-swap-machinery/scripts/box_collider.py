# -*- coding: utf-8 -*-
"""把 CoACD 凸包换成有向包围盒（OBB），只改几何类型不改分解。

动机：C8 把四点归因拆开后，碰撞体是最大的一项（30 pp）。
而 LIBERO 原碰撞体是 **542 个 box + 14 个 mesh**（横向 asset_gates.py 头部实测），
我们的工厂产出**全是 mesh**。那 30 pp 可能来自 mesh geom 与 box geom 的差别，
而不是凸分解质量——这一条从没测过。

做法：对每块 CoACD 凸包取 OBB（trimesh 的 bounding_box_oriented），
写成 MJCF 的 <geom type="box" pos quat size>。分解方式、块数、参数全部不变，
唯一变量是几何类型。
"""
import argparse, glob, json, os, sys
import numpy as np, trimesh
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir
from msh_io import read_msh

if os.environ.get("OMP_NUM_THREADS") != "1" and not os.environ.get("ALLOW_MT"):
    sys.exit("需 OMP_NUM_THREADS=1 或设 ALLOW_MT=1（本轮验收允许多线程）")


def visual_mesh_of(xml_path):
    """该 XML 里 group=1 的视觉 mesh，各按自己的 scale 变换后合并（米制）。"""
    d = os.path.dirname(xml_path)
    root = ET.parse(xml_path).getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") != "mesh" or g.get("group") != "1":
            continue
        ma = assets.get(g.get("mesh"))
        if ma is None:
            continue
        p = os.path.join(d, ma.get("file", ""))
        if not os.path.exists(p):
            continue
        if p.endswith(".msh"):
            mm = read_msh(p)
            t = trimesh.Trimesh(vertices=np.array(mm["vert"], float),
                                faces=np.array(mm["face"], int), process=False)
        else:
            t = trimesh.load(p, force="mesh", process=False)
        t.apply_scale([float(x) for x in ma.get("scale", "1 1 1").split()])
        if g.get("pos"):
            t.apply_translation([float(x) for x in g.get("pos").split()])
        pieces.append(t)
    if not pieces:
        return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def obb_of(mesh):
    """返回 (半边长 size[3], 位置 pos[3], 四元数 quat[4] wxyz)。"""
    box = mesh.bounding_box_oriented
    T = np.asarray(box.primitive.transform, float)
    ext = np.asarray(box.primitive.extents, float)
    R = T[:3, :3]
    pos = T[:3, 3]
    # 旋转矩阵 → 四元数（wxyz），用 trimesh 的工具避免自己写错
    from trimesh.transformations import quaternion_from_matrix
    q = quaternion_from_matrix(T)      # 返回 wxyz
    return ext / 2.0, pos, q


def rewrite(xml_path, threshold, seed, dry=False):
    import coacd
    d = os.path.dirname(xml_path)
    base = os.path.splitext(os.path.basename(xml_path))[0]
    vis = visual_mesh_of(xml_path)
    if vis is None:
        print(f"  {base}: 无视觉 mesh，跳过"); return None
    vis.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(vis.vertices, float), np.asarray(vis.faces, np.int32))
    parts = coacd.run_coacd(cm, threshold=threshold, seed=seed, real_metric=False,
                            merge=True, max_convex_hull=42, mcts_max_depth=5,
                            mcts_nodes=40, mcts_iterations=250, pca=True,
                            preprocess_resolution=50, resolution=2000)
    boxes = []
    for V, F in parts:
        h = trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
        boxes.append(obb_of(h))

    tree = ET.parse(xml_path); root = tree.getroot()
    n_removed = 0
    proto = None
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("group") == "0":
                proto = proto or dict(g.attrib)
                body.remove(g); n_removed += 1
    if proto is None:
        print(f"  {base}: 无 group=0 几何，跳过"); return None
    target = None
    for body in root.iter("body"):
        if any(x.get("group") == "1" for x in body.findall("geom")):
            target = body; break
    if target is None:
        print(f"  {base}: 找不到承载 body，跳过"); return None
    keep = {k: proto[k] for k in ("solimp", "solref", "density", "friction")
            if k in proto}
    for size, pos, q in boxes:
        a = dict(keep)
        a.update({"type": "box", "group": "0", "rgba": "0.8 0.8 0.8 0.0",
                  "size": " ".join(f"{v:.6f}" for v in size),
                  "pos": " ".join(f"{v:.6f}" for v in pos),
                  "quat": " ".join(f"{v:.6f}" for v in q)})
        ET.SubElement(target, "geom", a)
    if not dry:
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    print(f"  {base}: {len(boxes)} 块凸包 → {len(boxes)} 个 box，"
          f"删除原碰撞 geom {n_removed} 个{'（dry）' if dry else ''}", flush=True)
    return len(boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", default="all")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    names = CATS if a.objects == "all" else a.objects.split(",")
    total = 0
    for name in names:
        print(name)
        for xml in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
            total += rewrite(xml, a.threshold, a.seed, a.dry) or 0
    print("box 总数:", total)


if __name__ == "__main__":
    main()
