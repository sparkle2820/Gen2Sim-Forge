"""Hunyuan3D 2.1, shape only, three seeds on the SAME input image TRELLIS.2 got.

The comparison this exists for: TRELLIS.2's O-Voxel is by design an open-surface
representation ("robustly represent surfaces with arbitrary topology (including
non-manifold and open surfaces) ... without requiring watertight meshes" -- its own
README), so its output carries hundreds of thousands of boundary edges and has to go
through the voxel repair, where 2 of 3 seeds died at the shipped pitch.  Hunyuan3D's
shape stack decodes to an occupancy grid and extracts an isosurface with
`skimage.measure.marching_cubes`, which is closed by construction.

Matting.  W5 handed TRELLIS.2 the raw PNG and let its own rembg run.  Hunyuan3D's demo
uses rembg too, but its u2net weights come from GitHub, which is unreachable from this
box, so the alpha is built from the background directly.

⚠️ The first version of this file got that wrong: it thresholded `max(RGB) > 8`, i.e.
it assumed a BLACK background, while `w5_render_input.py` renders against a WHITE
skybox (`rgb1="1 1 1"`).  The result marked 99.94% of pixels opaque -- no matting at
all, so Hunyuan3D was handed a fully-opaque frame while TRELLIS.2 got a properly matted
one.  That asymmetry ran AGAINST Hunyuan3D, not for it.  The threshold now matches the
one `w5_render_input.py` itself uses to report object coverage (`max(RGB) < 250`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/hy3d_src/repo/hy3dshape")

WEIGHTS = "/root/hy3d_weights"
SEEDS = (42, 43, 44)


def vram_mib() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=20)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return -1


def matte(path: str) -> Image.Image:
    """Alpha from the WHITE background w5_render_input.py renders against.

    Same test that script uses for its own coverage number: a pixel belongs to the
    object when it is not saturated white.  Deterministic, and needs no network.
    """
    rgb = np.asarray(Image.open(path).convert("RGB"))
    alpha = (rgb.max(axis=2) < 250).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True, help="basename for the exported meshes")
    ap.add_argument("--octree-resolution", type=int, default=384)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    import torch
    import trimesh
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    os.makedirs(args.out, exist_ok=True)
    img = matte(args.image)
    img.save(os.path.join(args.out, "input_rgba.png"))
    opaque = float((np.asarray(img)[..., 3] > 0).mean())
    print("input %s -> RGBA, %.2f%% of pixels opaque" % (args.image, 100 * opaque),
          flush=True)
    if opaque > 0.9:
        print("  WARNING: matte kept >90%% of the frame; the background threshold is "
              "probably wrong for this render", flush=True)

    t0 = time.perf_counter()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        WEIGHTS, subfolder="hunyuan3d-dit-v2-1", use_safetensors=False, device="cuda")
    load_s = time.perf_counter() - t0
    print("pipeline loaded in %.1f s, vram %d MiB" % (load_s, vram_mib()), flush=True)

    rows = []
    for seed in SEEDS:
        g = torch.Generator(device="cuda").manual_seed(seed)
        t = time.perf_counter()
        mesh = pipe(image=img, generator=g, num_inference_steps=args.steps,
                    octree_resolution=args.octree_resolution, mc_algo="mc",
                    output_type="trimesh")[0]
        secs = time.perf_counter() - t
        if isinstance(mesh, list):
            mesh = mesh[0]
        m = trimesh.Trimesh(vertices=np.asarray(mesh.vertices, dtype=np.float64),
                            faces=np.asarray(mesh.faces, dtype=np.int64), process=False)
        m.merge_vertices()
        _, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
        path = os.path.join(args.out, "%s_seed%d.glb" % (args.name, seed))
        m.export(path)
        rec = {"seed": seed, "seconds": round(secs, 1), "vram_mib": vram_mib(),
               "vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
               "watertight": bool(m.is_watertight), "euler": int(m.euler_number),
               "boundary_edges": int((counts == 1).sum()),
               "nonmanifold_edges": int((counts > 2).sum()),
               "extents": [float(v) for v in (m.bounds[1] - m.bounds[0])],
               "path": path}
        rows.append(rec)
        print("seed %d  %5.1fs  %7d faces  wt=%-5s euler=%-6d boundary=%-6d nonmanifold=%d"
              % (seed, secs, rec["faces"], rec["watertight"], rec["euler"],
                 rec["boundary_edges"], rec["nonmanifold_edges"]), flush=True)

    meta = {"model": "tencent/Hunyuan3D-2.1 (shape only)", "weights": WEIGHTS,
            "image": args.image, "octree_resolution": args.octree_resolution,
            "num_inference_steps": args.steps, "mc_algo": "mc",
            "matte": "alpha where max(RGB) < 250, matching w5_render_input.py's white skybox",
            "opaque_fraction": opaque, "load_s": round(load_s, 1), "runs": rows}
    with open(os.path.join(args.out, "generate.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("\nboundary edges: %s" % [r["boundary_edges"] for r in rows])
    print("wrote %s/generate.json" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
