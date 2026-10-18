#!/usr/bin/env python3
"""Put a generated mesh into a LIBERO object's frame: upright, yaw, size, position.

Replaces the Gen2Sim2Real round's ``align_axes``, which paired axes by sorting
bounding-box extents.  On near-isotropic objects that sort is unstable, and the
reflection it added for odd permutations turned objects over: in the 6-object
subset it put ``plate`` upside down and ``white_yellow_mug`` on its side, and gave
``moka_pot`` and ``tomato_sauce`` a 180-degree yaw (decision.md §52).  Fixing the
placement took the per-asset damage of fully generated assets from 0.331 to 0.162.

What replaced it, and why each step needs no guessing:

* **Up axis is a generator convention.**  The input images are rendered in the
  object's own frame with +z as image-up (``render_inputs_v2``); Hunyuan3D 2.1 and
  Seed3D 2.0 both return image-up as +y.  Measured, not assumed: the best-fitting
  up axis was +y for 6/6 objects for each generator (§52, §57).
* **Yaw follows the input camera.**  For inputs rendered from MuJoCo free-camera
  azimuth ``az`` (elevation 25 deg), the registered yaw is ``270 + (az - 35)`` deg:
  15 non-symmetric objects at az035 gave 270, both az125 mugs gave 0, an az215
  candidate gave 90 (§61).  So a factory can orient an asset with no original.
* **Registration is still used when an original exists** (swapping into LIBERO):
  it refines yaw and slides the mesh within the slack of the original's bounding
  box, which recentres e.g. a handle-less mug body that bbox-centring pushes half
  a handle-length sideways.  The mesh stays inside the original box, so LIBERO's
  placement sites (bottom/top/horizontal_radius) stay valid.

Scale is uniform ("fit inside the original bounding box"), never per-axis: a
per-axis fit would deform the very geometry being evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

#: Rotation taking each generator's "image-up" axis to +z.  Only generators whose
#: convention has been measured belong here; an unknown name is a KeyError.
UP_CONVENTION: dict[str, np.ndarray] = {
    "hunyuan3d-2.1": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
    "seed3d-2.0": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
}

#: Face budget for visual meshes.  Hunyuan3D's paint stage already emits 40k faces;
#: LIBERO's own visual meshes span 3.5k-66k.  Above it, CoACD time grows ~5x (§3.6j).
MAX_FACES = 40000


def yaw_matrix(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def camera_yaw_deg(azimuth_deg: float) -> float:
    """Yaw that puts a generated asset in the object frame, from the input camera.

    Valid for inputs rendered like ``render_inputs_v2`` (object frame, MuJoCo free
    camera, elevation 25 deg) and for the generators in ``UP_CONVENTION``.
    """
    return float((270.0 + (azimuth_deg - 35.0)) % 360.0)


def upright(mesh: trimesh.Trimesh, generator: str) -> trimesh.Trimesh:
    """Rotate so the generator's image-up axis becomes +z (textures ride along)."""
    T = np.eye(4); T[:3, :3] = UP_CONVENTION[generator]
    m = mesh.copy(); m.apply_transform(T)
    return m


def has_uv(mesh: trimesh.Trimesh) -> bool:
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    return uv is not None and len(uv) == len(mesh.vertices)


def decimate(mesh: trimesh.Trimesh, max_faces: int | None = MAX_FACES) -> trimesh.Trimesh:
    """Reduce to ``max_faces`` -- but never at the cost of the UVs.

    trimesh's quadric decimation returns a mesh without texture coordinates.  The
    old pipeline then fell back to a planar UV projection without saying so, and
    every Seed3D asset (1M faces) came out striped (§58).  A textured mesh over the
    budget is therefore an error here: decimate it upstream with a UV-preserving
    tool (``seed3d_decimate.py`` uses pymeshlab's texture-aware quadric collapse).
    """
    if max_faces is None or len(mesh.faces) <= max_faces:
        return mesh
    if has_uv(mesh):
        raise ValueError(f"{len(mesh.faces)} faces > {max_faces} on a textured mesh; this decimator "
                         "drops UVs -- pre-decimate with a UV-preserving tool")
    return mesh.simplify_quadric_decimation(face_count=max_faces)


def fit_into_box(mesh: trimesh.Trimesh, extents, center, offset=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    """Uniformly scale to fit inside ``extents``, centre on ``center + offset``."""
    m = mesh.copy()
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2)
    e = np.where(hi - lo == 0, 1.0, hi - lo)
    m.apply_scale(float(np.min(np.asarray(extents, float) / e)))
    m.apply_translation(np.asarray(center, float) + np.asarray(offset, float))
    return m


@dataclass(frozen=True)
class Registration:
    yaw: int                      #: degrees about +z, applied after ``upright``
    offset: tuple[float, float, float]  #: slide inside the bbox slack, reference units
    score: float                  #: symmetric Chamfer / reference bbox diagonal
    worst: float                  #: score of the worst yaw (how much yaw mattered)
    flat: bool                    #: yaw undetermined: symmetric or featureless shape


def register_pose(src_up: trimesh.Trimesh, ref: trimesh.Trimesh, *, n: int = 4000, step: int = 5,
                  shift_steps: int = 9) -> Registration:
    """Best yaw and in-box slide of an upright mesh against the original.

    For each yaw (``step``-degree grid) the mesh is fitted into the reference box
    and slid along each axis with slack by a coordinate search; the score is the
    symmetric mean Chamfer distance over ``n`` surface samples divided by the
    reference diagonal.  Samples use fixed seeds, so the result is deterministic.
    ``flat`` means the best yaw beat the worst by less than 15 %.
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

    best = None; scores = []
    for t in range(0, 360, step):
        R = yaw_matrix(t)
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
    return Registration(yaw=int(best[1]), offset=tuple(float(x) for x in best[2]),
                        score=round(float(best[0]), 5), worst=round(worst, 5),
                        flat=bool(worst < 1.15 * best[0]))
