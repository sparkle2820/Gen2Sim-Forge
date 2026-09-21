"""MuJoCo legacy binary MSH 读写。

LIBERO 的 MJCF 引用 visual/*_vis.msh 而非 .obj，所以资产替换必须产出 msh。
LIBERO 与 robosuite 均无生成代码（grep 无命中），此处自己实现。

格式：int32 nvert, nnormal, ntexcoord, nface
      float32 vert[nvert][3], normal[nnormal][3], texcoord[ntexcoord][2]
      int32   face[nface][3]
每顶点一个法线、一个 UV，正是 merge_vertices(merge_tex=True, merge_norm=True)
之后的布局——不焊接就写不出合法 msh。
"""
import struct
import numpy as np


def read_msh(path):
    with open(path, "rb") as f:
        buf = f.read()
    nv, nn, nt, nf = struct.unpack_from("<4i", buf, 0)
    o = 16
    vert = np.frombuffer(buf, "<f4", nv * 3, o).reshape(nv, 3); o += nv * 12
    norm = np.frombuffer(buf, "<f4", nn * 3, o).reshape(nn, 3); o += nn * 12
    uv   = np.frombuffer(buf, "<f4", nt * 2, o).reshape(nt, 2); o += nt * 8
    face = np.frombuffer(buf, "<i4", nf * 3, o).reshape(nf, 3); o += nf * 12
    if o != len(buf):
        raise ValueError(f"{path}: 解析后剩余 {len(buf)-o} 字节，格式不符")
    return dict(vert=vert, norm=norm, uv=uv, face=face)


def write_msh(path, vert, norm, uv, face):
    vert = np.ascontiguousarray(vert, "<f4")
    norm = np.ascontiguousarray(norm, "<f4")
    uv   = np.ascontiguousarray(uv,   "<f4")
    face = np.ascontiguousarray(face, "<i4")
    if not (len(vert) == len(norm) == len(uv)):
        raise ValueError("msh 要求每顶点一个法线和一个 UV；先做 merge_vertices"
                         f"(merge_tex=True, merge_norm=True)。现在 "
                         f"{len(vert)}/{len(norm)}/{len(uv)}")
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", len(vert), len(norm), len(uv), len(face)))
        f.write(vert.tobytes()); f.write(norm.tobytes())
        f.write(uv.tobytes());   f.write(face.tobytes())
