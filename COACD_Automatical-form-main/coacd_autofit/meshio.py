"""通用网格加载与清理。

跟原来 LIBERO 工具链最大的区别：不再依赖 MjModel 去解 .msh 二进制视觉网格，
直接用 trimesh 读用户给的原始网格文件(.obj/.stl/.ply/.glb/.off ...)。所以也
不需要再补惯性主轴坐标系那套 mesh_quat/mesh_pos 旋转——那是 MuJoCo 编译产物
特有的坑，原始文件里的顶点本来就在自己的坐标系下。

单位处理：CoACD 内部无量纲，但我们汇报的精度是 mm，所以要知道输入网格的单位。
默认按"米"处理(机器人仿真资产常见)，可用 unit=mm/cm/m 显式指定，内部统一换算
到米，再乘 1000 报成 mm。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

UNIT_TO_M = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def load_mesh(path: str | Path, unit: str = "m", scale: float = 1.0) -> trimesh.Trimesh:
    """读任意网格文件，合并重复/极近顶点，换算到米。返回单一 Trimesh。

    有的格式(glb/obj 带多个 group)读进来是 Scene，dump 合并成一个 mesh。

    ``scale``：MJCF 里 ``<mesh scale="k k k">`` 的那个 k。**必须传对**，否则整张表
    描述的是一个仿真里不存在的尺寸。LIBERO 的黑碗就是 0.7：原始 .obj 最长边
    159.68mm，仿真里实际是 111.78mm。threshold 本身是归一化量、与尺度无关
    （实测：同一 threshold 在两个尺度上都出 29 片，Hausdorff 比恰为 0.7000），
    所以缩放不改变分解结构，但**报出来的 mm 精度会整体差这个倍数**，
    "这一档等效多少物理容差" 也跟着错。
    """
    path = Path(path)
    if unit not in UNIT_TO_M:
        raise ValueError(f"unit 只支持 {list(UNIT_TO_M)}，收到 {unit!r}")

    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(
            [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"{path} 读出来不是有面的三角网格")

    mesh = loaded
    before_v = len(mesh.vertices)
    mesh.merge_vertices()
    factor = UNIT_TO_M[unit] * float(scale)
    if factor != 1.0:
        mesh.vertices = mesh.vertices * factor
    print(
        f"加载 {path.name}: 顶点={len(mesh.vertices)}(合并掉 {before_v - len(mesh.vertices)} "
        f"个重复/极近顶点)  面={len(mesh.faces)}  单位={unit}  scale={scale}  "
        f"最长边={float(np.asarray(mesh.extents).max())*1000:.2f}mm  "
        f"watertight={mesh.is_watertight}",
        flush=True,
    )
    return mesh


def clean_and_merge_solid(mesh: trimesh.Trimesh, junk_extent_mm: float = 1.0) -> trimesh.Trimesh:
    """把一个可能由多个连通分量组成的网格处理成单一真实体，供 CoACD 使用。

    (逻辑照搬自原 coacd_fit_check.clean_and_merge_solid，已在多个 LIBERO 资产上验证)

    - 好几个各自封闭、互相嵌入/贴合拼出来的实体(比如柱子插进底板)：网格里从没被
      布尔合并过，CoACD 面对这种"同一块空间被两个实体重复声明为内部"的无效拓扑
      搜索会显著变慢，先 manifold 布尔并集合成一个实体。
    - 近零体积的垃圾碎片(扫描/导出噪声，几个顶点的退化三角形)：跟主体既不重叠也
      不接触，直接按最长边阈值丢弃。

    只有一块干净分量的(多数物体)原样返回。
    """
    parts = mesh.split(only_watertight=False)
    if len(parts) == 1:
        return mesh

    junk_extent_m = junk_extent_mm / 1000
    kept = [p for p in parts if p.extents.max() >= junk_extent_m]
    dropped = len(parts) - len(kept)
    if dropped:
        print(f"    丢弃 {dropped} 个近零体积的垃圾碎片(最长边 < {junk_extent_mm}mm)", flush=True)
    if not kept:
        return mesh
    if len(kept) == 1:
        return kept[0]

    # 布尔并只对【各自封闭的实体】有意义 —— docstring 里"柱子插进底板"那种。
    # LIBERO 里碗/盆/锅是开口壳体，分量不是 volume：manifold 引擎会抛
    # `ValueError: Not all meshes are volumes!`，而缺这个可选依赖时先抛
    # `ModuleNotFoundError: No module named 'manifold3d'`。两种报错都不指向
    # 「这个网格本来就不该做布尔并」，而默认又是开着的，于是这类资产在第一步就卡死。
    # 先判定再决定做不做，做不了就说清原因并原样交给 CoACD（它本来就能处理开口网格）。
    open_shell = [i for i, p in enumerate(kept) if not p.is_watertight]
    if open_shell:
        print(f"    {len(kept)} 个连通分量里有 {len(open_shell)} 个不是闭合实体"
              f"(开口壳体，如碗/盆/锅)，跳过布尔并 —— 并集只对各自封闭的实体有意义；"
              f"CoACD 本身能直接处理开口网格", flush=True)
        return mesh

    try:
        print(f"    布尔合并 {len(kept)} 个连通分量为一个实体...", flush=True)
        return trimesh.boolean.union(kept, engine="manifold")
    except ImportError as exc:
        raise SystemExit(
            f"这个网格有 {len(kept)} 个各自封闭的连通分量，需要布尔并才能交给 CoACD，"
            f"但缺少可选依赖 manifold3d：\n"
            f"    pip install manifold3d      （或 pip install -e '.[solid]'）\n"
            f"    也可以加 --no-merge-solid 跳过合并，代价是 CoACD 在重叠实体上会显著变慢。\n"
            f"  原始错误：{exc}") from exc


def bbox_diag_mm(mesh: trimesh.Trimesh) -> float:
    """包围盒对角线长度(mm)——相对单位的归一化分母。"""
    return float(np.linalg.norm(mesh.extents) * 1000)
