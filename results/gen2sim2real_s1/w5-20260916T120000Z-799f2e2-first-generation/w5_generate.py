"""W5 step 1: three seeds from one input image, in one process.

The plan asks for three seeds so the generator's variance is visible rather than
assumed. They run in a single process because W5 step 0 measured
`from_pretrained` at 82 s against a 21 s generation -- loading three times would
spend four fifths of the run on disk.

The input is a MuJoCo render of LIBERO's own `tomato_sauce`, so the benchmark
mesh is available as ground truth for the comparison that follows. Note for the
record: that asset is a CYLINDRICAL CAN, not a box, which the plan's D1 calls it
throughout.

`512` is the resolution, following step 0: it peaked at 4.8 GiB against 14.5 for
`1024`, generated in 21 s against 74, and came out with the FEWEST topological
defects of the three (Euler 16196 against 51946), which is what the watertight
gate downstream cares about.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, "/root/TRELLIS2")
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PARTIAL: dict = {}


def gpu_used_mib(i: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                          "--format=csv,noheader,nounits", "-i", str(i)],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[0])


class Poller:
    def __init__(self, i, period=0.5):
        self.i, self.period, self.peak = i, period, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, gpu_used_mib(self.i))
                PARTIAL["peak_nvidia_smi_mib"] = self.peak
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/root/w5_input/tomato_sauce_az035.png")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--pipeline-type", default="512")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--outdir", default="/root/w5_gen")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.chdir("/root/TRELLIS2")
    PARTIAL.update({"image": args.image, "pipeline_type": args.pipeline_type,
                    "out": os.path.join(args.outdir, "generate.json"),
                    "seeds": []})

    with Poller(args.gpu):
        import o_voxel
        import torch
        from PIL import Image
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        t0 = time.perf_counter()
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        pipeline.cuda()
        load_s = time.perf_counter() - t0
        PARTIAL["load_s"] = round(load_s, 1)
        print("pipeline loaded in %.1fs" % load_s, flush=True)

        image = Image.open(args.image)
        for seed in [int(s) for s in args.seeds.split(",")]:
            rec = {"seed": seed}
            t = time.perf_counter()
            mesh = pipeline.run(image, seed=seed,
                                pipeline_type=args.pipeline_type)[0]
            torch.cuda.synchronize()
            rec["run_s"] = round(time.perf_counter() - t, 1)
            rec["mesh_vertices"] = int(mesh.vertices.shape[0])
            rec["mesh_faces"] = int(mesh.faces.shape[0])
            mesh.simplify(16777216)

            t = time.perf_counter()
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                coords=mesh.coords, attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=1000000, texture_size=4096,
                remesh=True, remesh_band=1, remesh_project=0, verbose=False)
            rec["to_glb_s"] = round(time.perf_counter() - t, 1)
            path = os.path.join(args.outdir, "tomato_sauce_seed%d.glb" % seed)
            try:
                glb.export(path, extension_webp=True)
                rec["texture_format"] = "webp"
            except Exception as exc:  # noqa: BLE001
                rec["webp_error"] = "%s: %s" % (type(exc).__name__, exc)
                glb.export(path)
                rec["texture_format"] = "png"
            rec["glb_bytes"] = os.path.getsize(path)
            rec["path"] = path
            PARTIAL["seeds"].append(rec)
            print("seed %d: run %.1fs  to_glb %.1fs  %d verts %d faces  %.1f MB"
                  % (seed, rec["run_s"], rec["to_glb_s"], rec["mesh_vertices"],
                     rec["mesh_faces"], rec["glb_bytes"] / 2**20), flush=True)
        PARTIAL["peak_torch_allocated_mib"] = round(
            torch.cuda.max_memory_allocated(args.gpu) / 2**20, 1)

    with open(PARTIAL["out"], "w") as f:
        json.dump(PARTIAL, f, indent=1)
    print(json.dumps(PARTIAL, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        PARTIAL["error"] = "%s: %s" % (type(exc).__name__, exc)
        p = PARTIAL.get("out", "/root/w5_gen/partial.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            json.dump(PARTIAL, fh, indent=1)
        print("failed; wrote what was measured to %s" % p, flush=True)
        raise
