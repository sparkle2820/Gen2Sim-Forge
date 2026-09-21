# -*- coding: utf-8 -*-
"""把生成网格换进 LIBERO 的视觉 msh。

尺度规则（D18，2026-09-20 实测）：归一到**原 msh 的原始单位包围盒**，
XML 里的 scale 一律不动。理由有二：
  1. wine_bottle_red_main_vis.msh 被两个 XML 以 0.5 与 0.7 两种 scale 引用，
     尺度一旦烘焙进 msh，两个引用点必有一个走形。
  2. body 下的 bottom_site / top_site / horizontal_radius_site 是 LIBERO 放置物体用的，
     与尺寸绑定。包围盒不变则这三个 site 继续有效，不必改写。

对齐：生成网格的朝向不保证与 LIBERO 的物体坐标系一致。此处只做
「主轴按包围盒边长排序后对齐 + 各轴独立缩放到原包围盒」，
这是可复现的确定性规则，但**不保证语义正确**（杯把朝向等）。
语义对齐留给上游 S1 的规范化阶段，本模块不隐式替它决定。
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


def mesh_to_msh_arrays(mesh: trimesh.Trimesh):
    """焊接到「每顶点唯一法线与 UV」，返回 msh 需要的四个数组。

    msh 格式本身要求 nvert == nnormal == ntexcoord，所以这一步不是可选的；
    merge_vertices 的默认参数不合并只因 UV/法线不同而重复的顶点，必须显式开两个开关。
    """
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
