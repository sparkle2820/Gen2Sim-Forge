"""Unpack the Seed3D archives and stage the meshes for the box.

Each task returns a zip holding `pbr/mesh_textured_pbr.glb`.  The GLB duplicates
vertices at UV seams, so the box-side loader's position weld is what makes it read as
the closed mesh it is (55462 "boundary edges" under the default weld, zero under the
right one).  Nothing is welded here -- the file is passed through untouched so that the
same loader every other arm meets is the one that handles it.
"""
from __future__ import annotations

import glob
import os
import shutil
import zipfile

SRC = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SRC, "staged")

os.makedirs(OUT, exist_ok=True)
for z in sorted(glob.glob(os.path.join(SRC, "out", "tomato_sauce_seed*.zip"))):
    seed = z.rsplit("seed", 1)[1].split(".")[0]
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.lower().endswith((".glb", ".obj"))]
        if not names:
            print("no mesh in %s: %s" % (os.path.basename(z), f.namelist()))
            continue
        pick = max(names, key=lambda n: f.getinfo(n).file_size)
        dst = os.path.join(OUT, "tomato_sauce_seed%s%s"
                           % (seed, os.path.splitext(pick)[1]))
        with f.open(pick) as r, open(dst, "wb") as w:
            shutil.copyfileobj(r, w)
    print("seed %-3s <- %-32s %.1f MB" % (seed, pick, os.path.getsize(dst) / 1e6))
print("staged in", OUT)
