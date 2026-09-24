# -*- coding: utf-8 -*-
"""把生成网格换进 LIBERO 的视觉 msh。

尺度规则（D18，2026-09-20 实测）：归一到**原 msh 的原始单位包围盒**，
XML 里的 scale 一律不动。理由有二：
  1. wine_bottle_red_main_vis.msh 被两个 XML 以 0.5 与 0.7 两种 scale 引用，
     尺度一旦烘焙进 msh，两个引用点必有一个走形。
  2. body 下的 bottom_site / top_site / horizontal_radius_site 是 LIBERO 放置物体用的，
     与尺寸绑定。包围盒不变则这三个 site 继续有效，不必改写。

对齐有两套，旧的保留只为复现 C6/C7/D3a/D4c：
  - 旧（align_axes）：主轴按包围盒边长排序配对。§52 实测它在 D2a 子集 6 件里
    把 2 件的上轴放错（plate 倒扣、white_yellow_mug 侧躺），另 2 件偏航差 180°。
  - 新（replace_object_visual，§52 起）：上轴按生成器约定（upright），
    偏航与包围盒内平移对原件配准（register_pose）。多部件对象整件只写一次。
"""
import os
import numpy as np
import trimesh


def align_axes(mesh: trimesh.Trimesh, target_extents):
    """按包围盒边长排序配对主轴，把 mesh 转到与 target 同序。

    为什么需要：生成器的规范朝向不保证与 LIBERO 的物体坐标系一致。
    实测 milk 生成件 2.53:1:1.01（X 最长）对目标 1:2.64:1.02（Y 最长），
    不置换直接等比缩放会把物体压到 1/6.7。

    只按边长排序，不做语义对齐（杯把朝向等仍需上游 S1 规范化）。
    返回 (转过的 mesh, 轴置换, 是否发生了置换)。

    ⚠ 已证有错（§52）：近似等边的物体上排序不稳定，奇置换补的反射会把物体倒扣。
    D2a 子集里 plate 被倒扣、white_yellow_mug 被放倒。新代码用 upright + register_pose。
    """
    src_ext = np.asarray(mesh.extents, float)
    tgt_ext = np.asarray(target_extents, float)
    # src 的第 i 长的轴，应当搬到 tgt 的第 i 长的轴上
    src_order = np.argsort(-src_ext)      # 从长到短的轴下标
    tgt_order = np.argsort(-tgt_ext)
    perm = np.zeros(3, dtype=int)
    for rank in range(3):
        perm[tgt_order[rank]] = src_order[rank]
    if tuple(perm) == (0, 1, 2):
        return mesh, perm, False
    R = np.zeros((3, 3))
    for out_axis, in_axis in enumerate(perm):
        R[out_axis, in_axis] = 1.0
    if np.linalg.det(R) < 0:              # 置换是奇排列时补一个反射，保持右手系
        R[2, :] *= -1.0
    T = np.eye(4); T[:3, :3] = R
    m = mesh.copy(); m.apply_transform(T)
    return m, perm, True


def normalize_to(mesh: trimesh.Trimesh, target_extents, *, per_axis=True):
    """把 mesh 平移到原点并缩放到 target_extents（原 msh 单位）。

    per_axis=True 精确匹配包围盒（会各向异性形变）；
    per_axis=False 等比缩放到能放进 target 的最大尺寸（保形，但某些轴偏小）。
    """
    m = mesh.copy()
    m.apply_translation(-m.bounds.mean(axis=0))
    ext = m.extents.copy()
    ext[ext == 0] = 1.0
    if per_axis:
        m.apply_scale(np.asarray(target_extents) / ext)
    else:
        m.apply_scale(float(np.min(np.asarray(target_extents) / ext)))
    return m


def mesh_to_msh_arrays(mesh: trimesh.Trimesh, *, uv_fix=False):
    """返回 msh 需要的四个数组（顶点、法线、UV、面），nvert == nnormal == ntexcoord。

    uv_fix=False 是旧写法，保留只为复现 C6/D3a/D3r/D3h 等旧条件；它有两个错（§58 实测）：
      1. 没把 V 翻成 msh 的约定（1 − v）→ 每块 UV 岛都采到贴图的错位置，贴图整体乱掉；
      2. merge_vertices(merge_tex=True) 是「不管 UV 也合并」，把 UV 接缝焊死 → 接缝处裂纹。
      另外缺 UV 时静默退回平面投影，这正是 Seed3D 抽稀丢 UV 时没人发现的原因。
    uv_fix=True：不合并、翻 V、缺 UV 直接报错。
    """
    if uv_fix:
        uv = getattr(getattr(mesh, "visual", None), "uv", None)
        if uv is None or len(uv) != len(mesh.vertices):
            raise ValueError("生成件缺逐顶点 UV（抽稀会丢 UV，先用保 UV 的抽稀降到上限以内）")
        uv = np.asarray(uv, np.float32).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        return (np.asarray(mesh.vertices, np.float32), np.asarray(mesh.vertex_normals, np.float32),
                uv, np.asarray(mesh.faces, np.int32))
    m = mesh.copy()
    m.merge_vertices(merge_tex=True, merge_norm=True)
    V = np.asarray(m.vertices, np.float32)
    N = np.asarray(m.vertex_normals, np.float32)
    uv = getattr(getattr(m, "visual", None), "uv", None)
    if uv is None or len(uv) != len(V):
        # 没有 UV 就退化为平面投影：msh 需要占位，材质另由贴图管线决定
        lo, hi = m.bounds
        span = np.where((hi - lo) == 0, 1.0, hi - lo)
        uv = ((V[:, :2] - lo[:2]) / span[:2]).astype(np.float32)
    F = np.asarray(m.faces, np.int32)
    return V, N, np.asarray(uv, np.float32), F


MAX_FACES = 40000
"""视觉网格的面数上限。

生成件 52.4-68.2 万面是 LIBERO 原件（1.46 万）的 36-46 倍。实测抽稀到 40k
花 0.4 s，把 CoACD 从 303.9 s 降到 55.9 s，凸包数不变——抽稀不是质量妥协，
是必经步骤。40k 的依据：Hunyuan3D 纹理栈自己的输出就是 40k 面，
且 LIBERO 视觉网格在 0.35-6.6 万面区间内。
"""


def decimate(mesh, max_faces=MAX_FACES):
    """面数超限则抽稀。trimesh 5.1 的第一个位置参数是 percent，必须用 face_count=。"""
    if max_faces is None or len(mesh.faces) <= max_faces:
        return mesh, len(mesh.faces)
    before = len(mesh.faces)
    return mesh.simplify_quadric_decimation(face_count=max_faces), before


def replace_visual(src_mesh_path, target_msh_path, *, per_axis=True, backup_dir=None,
                   max_faces=MAX_FACES):
    """用 src 的几何覆盖 target_msh，包围盒对齐到 target 原有的包围盒。

    超过 max_faces 先抽稀——见 MAX_FACES 的说明。传 None 可关闭。
    """
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from msh_io import read_msh, write_msh

    old = read_msh(target_msh_path)
    target_ext = old["vert"].max(0) - old["vert"].min(0)
    target_center = (old["vert"].max(0) + old["vert"].min(0)) / 2

    src = trimesh.load(src_mesh_path, force="mesh", process=False)
    src, faces_before = decimate(src, max_faces)
    src, perm, permuted = align_axes(src, target_ext)
    m = normalize_to(src, target_ext, per_axis=per_axis)
    m.apply_translation(target_center)

    V, N, uv, F = mesh_to_msh_arrays(m)
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        b = os.path.join(backup_dir, os.path.basename(target_msh_path))
        if not os.path.exists(b):
            with open(b, "wb") as f, open(target_msh_path, "rb") as g:
                f.write(g.read())
    write_msh(target_msh_path, V, N, uv, F)
    return dict(vertices=len(V), faces=len(F),
                faces_before_decimation=faces_before,
                decimated=bool(faces_before != len(src.faces)),
                axis_permutation=[int(x) for x in perm], axes_permuted=bool(permuted),
                target_extents=target_ext.tolist(),
                src_extents=src.extents.tolist())


UP_CONVENTION = {
    # 源 +y → +z。输入图在物体自身坐标系里以 +z 为画面上方渲染（render_inputs_v2），
    # Hunyuan3D 2.1 把画面上方输出为 +y。§52 实测 D2a 子集 6/6 的最优上轴都是 +y。
    "hunyuan3d-2.1": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    # Seed3D 2.0（方舟 doubao-seed3d-2-0-260328）：§57 同法实测，同 6 件 6/6 最优上轴也是 +y
    "seed3d-2.0": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
}


def upright(mesh, generator="hunyuan3d-2.1"):
    """按生成器的已知约定把「上」转到 +z。不看包围盒，也不需要参照物。"""
    T = np.eye(4); T[:3, :3] = UP_CONVENTION[generator]
    m = mesh.copy(); m.apply_transform(T)
    return m


def _yaw(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def register_pose(src_up, ref, *, n=4000, step=5, shift_steps=9):
    """已竖直的生成件对原件求偏航 + 包围盒内平移，缩放仍是等比装进原包围盒。

    偏航为什么要参照物：§52 实测 Hunyuan3D 的偏航不随输入相机走
    （moka_pot 配准在 270°，按相机方位推算应为约 305°），只能对着原件配。
    平移为什么限在余量内：D18 要求生成件落在原包围盒内，放置用的三个 site 才有效；
    无把手的杯子装进含把手的包围盒后杯身偏出半个把手长，余量内平移把它移回去。
    打分：对称 Chamfer 均值 / 原件包围盒对角线。采样用固定种子，结果确定。
    返回 dict(yaw, offset, score, worst, flat)；flat 表示偏航分不出（对称体或无把手）。
    """
    from scipy.spatial import cKDTree
    V = np.asarray(src_up.vertices, float)
    P = np.asarray(trimesh.sample.sample_surface(src_up, n, seed=0)[0])
    O = np.asarray(trimesh.sample.sample_surface(ref, n, seed=1)[0])
    tO = cKDTree(O)
    rv = np.asarray(ref.vertices, float)
    ext, ctr = rv.max(0) - rv.min(0), (rv.max(0) + rv.min(0)) / 2
    diag = float(np.linalg.norm(ext))

    def cham(Q):
        return 0.5 * (tO.query(Q)[0].mean() + cKDTree(Q).query(O)[0].mean()) / diag

    best, scores = None, []
    for t in range(0, 360, step):
        R = _yaw(t)
        Vr = V @ R.T
        lo, hi = Vr.min(0), Vr.max(0)
        e = np.where(hi - lo == 0, 1.0, hi - lo)
        s = float(np.min(ext / e))
        Q0 = (P @ R.T - (lo + hi) / 2) * s + ctr
        slack = ext - e * s
        off = np.zeros(3); sc = cham(Q0)
        for ax in range(3):
            if slack[ax] <= 0.01 * ext[ax]:
                continue
            for dv in np.linspace(-slack[ax] / 2, slack[ax] / 2, shift_steps):
                o = off.copy(); o[ax] = dv
                c = cham(Q0 + o)
                if c < sc:
                    sc, off = c, o
        scores.append(sc)
        if best is None or sc < best[0]:
            best = (sc, t, off)
    worst = float(max(scores))
    return dict(yaw=int(best[1]), offset=[float(x) for x in best[2]],
                score=round(float(best[0]), 5), worst=round(worst, 5),
                flat=bool(worst < 1.15 * best[0]))


def replace_object_visual(xml_path, src_mesh_path, *, generator="hunyuan3d-2.1", uv_fix=True,
                          backup_dir=None, max_faces=MAX_FACES):
    """整件替换一个对象的视觉：竖直 → 对原件配准 → 写进第一个视觉 msh。

    多部件对象（moka_pot 的壶身 + 把手）：生成件本来就是整件，只写一次，
    按全部视觉 msh 的并集包围盒装进第一个 msh，其余视觉 geom 从 XML 删掉。
    旧口径（C6/D3a）把整件分别塞进每个 msh 的包围盒，把手 msh 里因此多出
    一个薄了三倍的整壶（§48）。
    各视觉 geom 须无 pos/quat 且 mesh scale 相同，否则 msh 坐标不可比，直接报错。
    uv_fix：见 mesh_to_msh_arrays。D3r/D3h 是用 uv_fix=False 建的（贴图乱，§58），复现它们要传 False。
    """
    import shutil
    import sys
    import xml.etree.ElementTree as ET
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from msh_io import read_msh, write_msh

    d = os.path.dirname(xml_path)
    tree = ET.parse(xml_path); root = tree.getroot()
    assets = {m.get("name"): m for m in root.iter("mesh")}
    parent = {c: p for p in root.iter() for c in p}
    vis = [g for g in root.iter("geom")
           if g.get("type") == "mesh" and g.get("group") == "1"
           and (assets.get(g.get("mesh")) is not None)
           and assets[g.get("mesh")].get("file", "").endswith(".msh")]
    if not vis:
        raise ValueError(f"{xml_path}: 无 msh 视觉 geom")
    scales = {assets[g.get("mesh")].get("scale", "1 1 1") for g in vis}
    if len(scales) > 1 or any(g.get("pos") or g.get("quat") for g in vis):
        raise ValueError(f"{xml_path}: 视觉 geom 带 pos/quat 或 scale 不一，msh 坐标不可比")

    paths = [os.path.join(d, assets[g.get("mesh")].get("file")) for g in vis]
    parts = []
    for p in paths:
        o = read_msh(p)
        parts.append(trimesh.Trimesh(np.asarray(o["vert"], float),
                                     np.asarray(o["face"]), process=False))
    ref = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]

    src = trimesh.load(src_mesh_path, force="mesh", process=False)
    src, faces_before = decimate(src, max_faces)
    src = upright(src, generator)
    reg = register_pose(src, ref)

    m = src.copy(); T = np.eye(4); T[:3, :3] = _yaw(reg["yaw"]); m.apply_transform(T)
    rv = np.asarray(ref.vertices, float)
    ext, ctr = rv.max(0) - rv.min(0), (rv.max(0) + rv.min(0)) / 2
    m = normalize_to(m, ext, per_axis=False)
    m.apply_translation(ctr + np.asarray(reg["offset"]))

    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        for p in paths + [xml_path]:
            b = os.path.join(backup_dir, os.path.basename(p))
            if not os.path.exists(b):
                shutil.copy2(p, b)
    V, N, uv, F = mesh_to_msh_arrays(m, uv_fix=uv_fix)
    write_msh(paths[0], V, N, uv, F)
    removed = []
    for g in vis[1:]:
        parent[g].remove(g); removed.append(g.get("mesh"))
    if removed:
        tree.write(xml_path, encoding="unicode")
    return dict(reg, generator=generator, uv_fix=bool(uv_fix), n_parts=len(vis), removed_geoms=removed,
                written=os.path.relpath(paths[0], d), faces=len(F),
                faces_before_decimation=faces_before)
