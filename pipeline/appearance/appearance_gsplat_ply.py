#!/usr/bin/env python3
"""Interchange writer/reader between ``gsplat_npz_v1`` and the 3DGS ``.ply``.

``gsplat_npz_v1`` deliberately refuses to guess producer conventions (see
``appearance_gsplat_artifact``): it stores *activated*, metric values.  Every
third-party 3DGS viewer, by contrast, reads the INRIA PLY layout, which stores
*unactivated* values.  Somewhere the two have to be bridged, and the bridge is
exactly the guesswork the npz format refused -- so this module is where those
conventions get declared once, in the open, and pinned by a test.

The four declared inversions (INRIA layout -> our activated arrays):

    scale_{0,1,2}   log(scales_m)            exp() on read
    opacity         logit(opacities)         sigmoid() on read
    rot_{0..3}      quaternion, w first      unchanged (we store wxyz too)
    f_dc_{0,1,2}    SH band-0 coefficient    color = 0.5 + C0 * f_dc

That last line is the one that bites.  ``stage1a_gs_r0`` hands gsplat's
``rasterization`` a ``[N,3]`` ``colors`` tensor, and at that shape gsplat treats
the values as **direct linear RGB** -- it never evaluates an SH basis.  Those
RGB values are then parked in the npz's degree-0 ``sh_coefficients`` slot
because that is the only slot the format has.  A viewer reading them back as
f_dc would apply ``0.5 + C0 * x`` and render the asset washed out and wrong.
So the colour convention is a REQUIRED argument here, not a default, and the
file records which one it was written under.

Opacity needs one guard: ``logit`` is infinite at 0 and 1, and a long fit does
drive sigmoid outputs to exactly 1.0 in float32.  Those are clamped to
``OPACITY_EPS`` and the count is reported -- never silently written as ``inf``,
which most viewers parse into a NaN splat.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# INRIA / graphdeco "gaussian-splatting" band-0 basis value, sqrt(1/(4*pi)).
PLY_SH_C0 = 0.28209479177387814

# One source of truth: the NPZ format owns these names, because that is where
# the encoding is recorded.  Defining them again here would let the PLY writer
# and the artifact loader drift apart silently.
from appearance_gsplat_artifact import (  # noqa: E402
    COLOR_DIRECT_RGB,
    COLOR_ENCODINGS as COLOR_CONVENTIONS,
    COLOR_SH_DC,
)

OPACITY_EPS = 1e-6
_COMMENT_PREFIX = "comment convexwarp_color_convention "


def _rgb_to_f_dc(values: np.ndarray) -> np.ndarray:
    return (values - 0.5) / PLY_SH_C0


def _f_dc_to_rgb(values: np.ndarray) -> np.ndarray:
    return 0.5 + PLY_SH_C0 * values


def _check_convention(color_convention: str) -> str:
    if color_convention not in COLOR_CONVENTIONS:
        raise ValueError(
            "color_convention must be one of %r; got %r"
            % (list(COLOR_CONVENTIONS), color_convention)
        )
    return color_convention


def _property_names(sh_degree: int) -> list:
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    rest = 3 * ((sh_degree + 1) ** 2 - 1)
    names += ["f_rest_%d" % i for i in range(rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += ["rot_%d" % i for i in range(4)]
    return names


def write_splat_ply(
    path,
    *,
    means_splat_m: np.ndarray,
    quats_wxyz: np.ndarray,
    scales_m: np.ndarray,
    opacities: np.ndarray,
    sh_coefficients: np.ndarray,
    color_convention: str,
) -> dict:
    """Write activated npz-convention arrays as a binary little-endian 3DGS PLY.

    Returns a report: point count, SH degree, and how many opacities had to be
    clamped away from the poles of ``logit``.
    """
    convention = _check_convention(color_convention)
    means = np.asarray(means_splat_m, dtype=np.float32)
    quats = np.asarray(quats_wxyz, dtype=np.float32)
    scales = np.asarray(scales_m, dtype=np.float32)
    opac = np.asarray(opacities, dtype=np.float32)
    sh = np.asarray(sh_coefficients, dtype=np.float32)
    count = int(means.shape[0])
    if sh.ndim != 3 or sh.shape[0] != count or sh.shape[2] != 3:
        raise ValueError("sh_coefficients must have shape [G,(degree+1)^2,3]")
    coefficients = int(sh.shape[1])
    degree = int(round(coefficients ** 0.5)) - 1
    if (degree + 1) ** 2 != coefficients:
        raise ValueError("sh_coefficients axis 1 must equal (degree+1)^2")
    if np.any(scales <= 0.0):
        raise ValueError("scales_m must be strictly positive activated scales")

    clamped = int(np.count_nonzero((opac <= OPACITY_EPS) | (opac >= 1.0 - OPACITY_EPS)))
    safe = np.clip(opac, OPACITY_EPS, 1.0 - OPACITY_EPS).astype(np.float64)
    opacity_logit = np.log(safe / (1.0 - safe)).astype(np.float32)
    log_scales = np.log(scales.astype(np.float64)).astype(np.float32)

    band0 = sh[:, 0, :]
    f_dc = _rgb_to_f_dc(band0) if convention == COLOR_DIRECT_RGB else band0
    # INRIA orders f_rest channel-major: every coefficient of R, then G, then B.
    f_rest = sh[:, 1:, :].transpose(0, 2, 1).reshape(count, -1)

    columns = [
        means, np.zeros((count, 3), dtype=np.float32), f_dc.astype(np.float32),
        f_rest.astype(np.float32), opacity_logit[:, None], log_scales, quats,
    ]
    table = np.concatenate([np.asarray(c, dtype=np.float32) for c in columns], axis=1)
    names = _property_names(degree)
    if table.shape[1] != len(names):
        raise RuntimeError(
            "assembled %d columns for %d declared properties" % (table.shape[1], len(names))
        )

    header = ["ply", "format binary_little_endian 1.0",
              _COMMENT_PREFIX + convention,
              "element vertex %d" % count]
    header += ["property float %s" % n for n in names]
    header.append("end_header")
    out = Path(path)
    with out.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        stream.write(np.ascontiguousarray(table, dtype="<f4").tobytes())
    return {"path": str(out), "point_count": count, "sh_degree": degree,
            "color_convention": convention, "opacities_clamped": clamped,
            "bytes": out.stat().st_size}


def read_splat_ply(path) -> dict:
    """Read a binary 3DGS PLY back into activated npz-convention arrays.

    The colour convention comes from our own comment line when present.  A file
    without it was written by a third-party producer, and third-party producers
    mean ``sh_dc`` -- that is the assumption, and it is recorded in the result.
    """
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    cut = raw.find(marker)
    if cut < 0:
        raise ValueError("not a PLY: no end_header")
    header = raw[:cut].decode("ascii").splitlines()
    body = raw[cut + len(marker):]
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("only binary_little_endian 1.0 is supported")

    convention, declared = COLOR_SH_DC, False
    count = None
    names = []
    for line in header:
        if line.startswith(_COMMENT_PREFIX):
            convention = _check_convention(line[len(_COMMENT_PREFIX):].strip())
            declared = True
        elif line.startswith("element vertex "):
            count = int(line.split()[-1])
        elif line.startswith("property "):
            parts = line.split()
            if parts[1] != "float":
                raise ValueError("only float properties are supported; got %r" % line)
            names.append(parts[2])
    if count is None:
        raise ValueError("PLY header has no element vertex count")

    table = np.frombuffer(body, dtype="<f4", count=count * len(names)).reshape(count, len(names))
    index = {n: i for i, n in enumerate(names)}
    rest_names = sorted((n for n in names if n.startswith("f_rest_")),
                        key=lambda n: int(n.split("_")[-1]))
    coefficients = 1 + len(rest_names) // 3
    degree = int(round(coefficients ** 0.5)) - 1
    if (degree + 1) ** 2 != coefficients:
        raise ValueError("f_rest_* count %d is not 3*((d+1)^2-1)" % len(rest_names))

    band0 = table[:, [index["f_dc_0"], index["f_dc_1"], index["f_dc_2"]]]
    sh = np.empty((count, coefficients, 3), dtype=np.float32)
    sh[:, 0, :] = _f_dc_to_rgb(band0) if convention == COLOR_DIRECT_RGB else band0
    if rest_names:
        rest = table[:, [index[n] for n in rest_names]]
        sh[:, 1:, :] = rest.reshape(count, 3, coefficients - 1).transpose(0, 2, 1)

    logits = table[:, index["opacity"]].astype(np.float64)
    scales = np.exp(table[:, [index["scale_%d" % i] for i in range(3)]].astype(np.float64))
    return {
        "means_splat_m": np.ascontiguousarray(table[:, [index["x"], index["y"], index["z"]]]),
        "quats_wxyz": np.ascontiguousarray(table[:, [index["rot_%d" % i] for i in range(4)]]),
        "scales_m": scales.astype(np.float32),
        "opacities": (1.0 / (1.0 + np.exp(-logits))).astype(np.float32),
        "sh_coefficients": sh,
        "point_count": count, "sh_degree": degree,
        "color_convention": convention, "color_convention_declared": declared,
    }
