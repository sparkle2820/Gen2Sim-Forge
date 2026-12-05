#!/usr/bin/env python3
"""MuJoCo's legacy binary ``.msh`` mesh format, read and written.

LIBERO's object MJCFs load their visual meshes from ``visual/*_vis.msh``, not from
the ``.obj`` files lying next to them, so swapping a generated mesh into a LIBERO
object means producing an ``.msh``.  Neither LIBERO nor robosuite ships a writer.

Layout (little-endian): ``int32 nvert, nnormal, ntexcoord, nface``, then
``float32 vert[nvert][3]``, ``normal[nnormal][3]``, ``texcoord[ntexcoord][2]``,
``int32 face[nface][3]``.  Vertices, normals and texcoords are indexed together, so
a vertex that sits on a UV seam must be *duplicated*, one copy per UV.  Welding such
vertices "to make the counts match" (``trimesh.merge_vertices(merge_tex=True)``)
keeps the counts equal and silently tears every seam -- the Gen2Sim2Real round of
2026-09-24 found every generated texture it had swapped in was mapped wrong partly
for that reason (decision.md §58).

Texcoord convention: the ``.msh`` V axis is flipped relative to OBJ/trimesh
(``v_msh = 1 - v_obj``).  That flip is the caller's job (see
``libero_visual_swap.mesh_to_msh_arrays``); this module stores what it is given.

The reader refuses a file with trailing bytes: a size mismatch means the header was
misread, and a mesh parsed from the wrong offsets still loads -- as garbage.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import TypedDict

import numpy as np

_HEADER = struct.Struct("<4i")


class MshArrays(TypedDict):
    vert: np.ndarray
    norm: np.ndarray
    uv: np.ndarray
    face: np.ndarray


def read_msh(path: str | Path) -> MshArrays:
    """Parse an ``.msh`` file into its four arrays (read-only views of the bytes)."""
    buf = Path(path).read_bytes()
    if len(buf) < _HEADER.size:
        raise ValueError(f"{path}: {len(buf)} bytes, shorter than the msh header")
    nv, nn, nt, nf = _HEADER.unpack_from(buf, 0)
    o = _HEADER.size
    vert = np.frombuffer(buf, "<f4", nv * 3, o).reshape(nv, 3); o += nv * 12
    norm = np.frombuffer(buf, "<f4", nn * 3, o).reshape(nn, 3); o += nn * 12
    uv = np.frombuffer(buf, "<f4", nt * 2, o).reshape(nt, 2); o += nt * 8
    face = np.frombuffer(buf, "<i4", nf * 3, o).reshape(nf, 3); o += nf * 12
    if o != len(buf):
        raise ValueError(f"{path}: {len(buf) - o} bytes left after parsing; not an msh file")
    return MshArrays(vert=vert, norm=norm, uv=uv, face=face)


def write_msh(path: str | Path, vert, norm, uv, face) -> None:
    """Write the four arrays; vertices, normals and texcoords must be equally many."""
    vert = np.ascontiguousarray(vert, "<f4")
    norm = np.ascontiguousarray(norm, "<f4")
    uv = np.ascontiguousarray(uv, "<f4")
    face = np.ascontiguousarray(face, "<i4")
    if not (len(vert) == len(norm) == len(uv)):
        raise ValueError(
            "msh needs one normal and one texcoord per vertex; duplicate seam vertices "
            "(do NOT weld them with merge_tex=True, that tears the UV seams). "
            f"Got {len(vert)} vertices / {len(norm)} normals / {len(uv)} texcoords")
    if vert.ndim != 2 or vert.shape[1] != 3 or uv.shape[1:] != (2,) or face.shape[1:] != (3,):
        raise ValueError(f"bad shapes: vert {vert.shape}, uv {uv.shape}, face {face.shape}")
    if len(face) and (face.min() < 0 or face.max() >= len(vert)):
        raise ValueError(f"face indices out of range [0, {len(vert)})")
    with open(path, "wb") as f:
        f.write(_HEADER.pack(len(vert), len(norm), len(uv), len(face)))
        f.write(vert.tobytes()); f.write(norm.tobytes())
        f.write(uv.tobytes()); f.write(face.tobytes())
