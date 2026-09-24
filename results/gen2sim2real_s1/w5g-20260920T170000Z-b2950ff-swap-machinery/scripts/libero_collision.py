# -*- coding: utf-8 -*-
"""D17：把 LIBERO 手工 box 碰撞体统一改写为 CoACD 凸包 mesh geom。

为什么不在 msh 单位里做凸分解：
  wine_bottle.xml 一个文件里 logo 用 scale=0.505、main/cork 用 0.5，
  同一 XML 内尺度都不统一。所以先把每个视觉 mesh 各按自己的 scale 变换到
  米制空间再合并，CoACD 在米制空间跑，产出的 obj 以 scale="1 1 1" 挂回去。

为什么碰撞体写 .obj 而不是 .msh：
  MuJoCo 直接读 obj，且 legacy msh 强制要求逐顶点法线与 UV，碰撞体不需要这些。
  原资产里 black_book 的碰撞就是 collision/*.stl，先例已在。

CoACD 单线程：多线程会导致逐次结果不同（x4 轮已证），OMP_NUM_THREADS 必须
在 python 启动前设好，运行时再设已经晚了。
"""
import os, sys, glob, argparse
import numpy as np
import trimesh
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msh_io import read_msh

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"

if os.environ.get("OMP_NUM_THREADS") != "1":
    sys.exit("必须以 OMP_NUM_THREADS=1 启动：CoACD 的不确定性来自 OpenMP 多线程")


def visual_mesh_of(xml_path):
    """把该 XML 里 group=1 的视觉 mesh 各按自己的 scale 变换后合并（米制）。"""
    d = os.path.dirname(xml_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    pieces = []
    for g in root.iter("geom"):
        if g.get("type") != "mesh" or g.get("group") != "1":
            continue
        ma = assets.get(g.get("mesh"))
        if ma is None:
            continue
        f = ma.get("file", "")
        p = os.path.join(d, f)
        if not os.path.exists(p):
            continue
        if f.endswith(".msh"):
            m = read_msh(p)
            mesh = trimesh.Trimesh(vertices=np.array(m["vert"], float),
                                   faces=np.array(m["face"], int), process=False)
        else:
            mesh = trimesh.load(p, force="mesh", process=False)
        s = [float(x) for x in ma.get("scale", "1 1 1").split()]
        mesh.apply_scale(s)
        pos = g.get("pos")
        if pos:
            mesh.apply_translation([float(x) for x in pos.split()])
        pieces.append(mesh)
    if not pieces:
        return None
    return trimesh.util.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def coacd_parts(mesh, threshold, seed):
    """参数取自横向已验证的 41 资产统一扫描口径（见本文件头部注释），
    不是工厂当前那组未经验证的 real_metric 参数。"""
    import coacd
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    cm = coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32))
    return coacd.run_coacd(cm, threshold=threshold, seed=seed,
                           real_metric=False, merge=True,
                           max_convex_hull=42, mcts_max_depth=5,
                           mcts_nodes=40, mcts_iterations=250, pca=True,
                           preprocess_resolution=50, resolution=2000)


def rewrite(xml_path, threshold, seed, dry):
    d = os.path.dirname(xml_path)
    base = os.path.splitext(os.path.basename(xml_path))[0]
    vis = visual_mesh_of(xml_path)
    if vis is None:
        print(f"  {base}: 无视觉 mesh，跳过"); return None
    parts = coacd_parts(vis, threshold, seed)
    outdir = os.path.join(d, "collision_coacd")
    os.makedirs(outdir, exist_ok=True)
    names = []
    for i, (V, F) in enumerate(parts):
        nm = f"{base}_coacd_{i}"
        pm = trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
        if not dry:
            pm.export(os.path.join(outdir, nm + ".obj"))
        names.append(nm)

    tree = ET.parse(xml_path)
    root = tree.getroot()
    asset = root.find("asset")
    # 旧的碰撞 mesh 资产（如 black_book_coll）留着无害，但重复 name 会报错，先清掉同名
    for m in list(asset.findall("mesh")):
        if m.get("name", "").startswith(base + "_coacd_"):
            asset.remove(m)
    for nm in names:
        ET.SubElement(asset, "mesh", {
            "file": f"collision_coacd/{nm}.obj", "name": nm, "scale": "1 1 1"})

    n_removed = 0
    proto = None
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("group") == "0":
                proto = proto or dict(g.attrib)
                body.remove(g); n_removed += 1
    if proto is None:
        print(f"  {base}: 没有 group=0 的碰撞 geom，跳过"); return None
    target = None
    for body in root.iter("body"):
        if body.get("name") == "object" or any(x.get("group") == "1" for x in body.findall("geom")):
            target = body; break
    if target is None:
        print(f"  {base}: 找不到承载 geom 的 body"); return None
    keep = {k: proto[k] for k in ("solimp", "solref", "density", "friction") if k in proto}
    for nm in names:
        a = dict(keep)
        a.update({"type": "mesh", "mesh": nm, "group": "0", "rgba": "0.8 0.8 0.8 0.0"})
        ET.SubElement(target, "geom", a)

    if not dry:
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    print(f"  {base}: 视觉 {len(vis.faces)} 面 → 凸包 {len(names)} 块，"
          f"删除原碰撞 geom {n_removed} 个{'（dry-run）' if dry else ''}")
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", default="all")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="归一化阈值（real_metric=False）；横向扫描区间 0.04-0.12")
    ap.add_argument("--threshold-json", default="",
                    help="按对象给阈值的 JSON：{对象名: 阈值}；缺的对象回落到 --threshold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, "/root")
    from libero_swap import CATS, object_dir
    names = CATS if a.objects == "all" else a.objects.split(",")
    per_obj = {}
    if a.threshold_json:
        import json
        per_obj = json.load(open(a.threshold_json))
    total = 0
    for name in names:
        th = float(per_obj.get(name, a.threshold))
        print(f"{name}  (threshold={th:g})")
        for xml in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
            r = rewrite(xml, th, a.seed, a.dry)
            total += r or 0
    print("凸包总数:", total)


if __name__ == "__main__":
    main()
