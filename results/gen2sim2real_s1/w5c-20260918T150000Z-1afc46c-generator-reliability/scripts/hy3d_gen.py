"""Hunyuan3D 2.1, shape only, three seeds on the SAME input image TRELLIS.2 got.

The comparison this exists for: TRELLIS.2's O-Voxel is by design an open-surface
representation ("robustly represent surfaces with arbitrary topology (including
non-manifold and open surfaces) ... without requiring watertight meshes" -- its own
README), so every one of its outputs carries thousands of topological defects and has
to go through the voxel repair, where 2 of 3 seeds died at the shipped pitch.
Hunyuan3D's shape stack decodes to an occupancy grid and extracts an isosurface with
`skimage.measure.marching_cubes` (`MCSurfaceExtractor`), which is closed by
construction.  Whether that survives contact with a real object is the question.

Held fixed against the W5 run: same input PNG, same three seeds (42/43/44).
Deliberately different, and recorded as such:
  * background removal.  W5 handed TRELLIS.2 the raw PNG and let its own rembg run.
    Hunyuan3D's demo uses rembg too, but its u2net weights come from GitHub, which is
    unreachable from this box.  The render is on pure black, so the alpha is built
    from the background directly -- a better matte than either model's segmenter, and
    it favours Hunyuan3D, which matters only if Hunyuan3D wins.
  * `mc_algo='mc'` is forced (skimage marching cubes) rather than the default, to
    avoid the `diso` dependency.  Both extractors read the same occupancy grid.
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
IMAGE = "/root/w5_input/tomato_sauce_az035.png"
OUT = "/root/hy3d_gen"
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
    """Alpha from the black background of a MuJoCo render; deterministic, no network."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    alpha = (rgb.max(axis=2) > 8).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--octree-resolution", type=int, default=384)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    import torch
    import trimesh
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    os.makedirs(OUT, exist_ok=True)
    img = matte(IMAGE)
    img.save(os.path.join(OUT, "input_rgba.png"))
    print("input %s -> RGBA, %d/%d px opaque (%.1f%%)"
          % (IMAGE, int((np.asarray(img)[..., 3] > 0).sum()), img.size[0] * img.size[1],
             100.0 * (np.asarray(img)[..., 3] > 0).mean()), flush=True)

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
        path = os.path.join(OUT, "tomato_sauce_seed%d.glb" % seed)
        m.export(path)
        rec = {"seed": seed, "seconds": round(secs, 1), "vram_mib": vram_mib(),
               "vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
               "watertight": bool(m.is_watertight), "euler": int(m.euler_number),
               "extents": [float(v) for v in (m.bounds[1] - m.bounds[0])],
               "path": path, "bytes": os.path.getsize(path)}
        rows.append(rec)
        print("seed %d  %5.1fs  %7d faces  watertight=%-5s euler=%-6d  extents %s"
              % (seed, secs, rec["faces"], rec["watertight"], rec["euler"],
                 [round(v, 4) for v in rec["extents"]]), flush=True)

    meta = {"model": "tencent/Hunyuan3D-2.1 (shape only)", "weights": WEIGHTS,
            "image": IMAGE, "octree_resolution": args.octree_resolution,
            "num_inference_steps": args.steps, "mc_algo": "mc",
            "matte": "alpha from black background, threshold max(RGB)>8",
            "load_s": round(load_s, 1), "runs": rows}
    with open(os.path.join(OUT, "generate.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("\nwatertight: %d of %d seeds" % (sum(r["watertight"] for r in rows), len(rows)))
    print("wrote %s/generate.json" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
