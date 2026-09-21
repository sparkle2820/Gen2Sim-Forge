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


def replace_visual(src_mesh_path, target_msh_path, *, per_axis=True, backup_dir=None):
    """用 src 的几何覆盖 target_msh，包围盒对齐到 target 原有的包围盒。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from msh_io import read_msh, write_msh

    old = read_msh(target_msh_path)
    target_ext = old["vert"].max(0) - old["vert"].min(0)
    target_center = (old["vert"].max(0) + old["vert"].min(0)) / 2

    src = trimesh.load(src_mesh_path, force="mesh", process=False)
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
                target_extents=target_ext.tolist(),
                src_extents=src.extents.tolist())
