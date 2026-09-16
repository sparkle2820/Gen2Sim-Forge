"""W5 step 0: can TRELLIS.2-4B run image->3D on one 3090, and at what cost?

The plan asks for peak VRAM and wall clock at 512 and 1024 before anything is
built on top, because the whole vertical slice depends on the answer: if 1024
does not fit on a 24 GB card the slice runs at 512, and if neither fits the plan
switches to EmbodiedGen.

`example.py` calls `pipeline.run(image)` with no `pipeline_type`, which takes the
default `1024_cascade` -- a third setting, distinct from both of the ones the
plan names, so it is measured too rather than assumed equivalent to `1024`.

Two numbers are reported for memory because they answer different questions:
torch's allocator high-water mark says what the model asked for, and the
nvidia-smi figure (polled in a thread) says what the process actually held,
which is what decides whether a second job fits beside it.

Sized before launching, per CLAUDE.md: the checkpoint is 16 GB on disk and the
card has 24 GB, so 512 is expected to fit and 1024 is the open question. The
guard below refuses to start rather than discovering it as an OOM mid-run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

# the package is a source checkout, not an installed distribution; sys.path[0]
# is this script's directory, so chdir alone does not make it importable
sys.path.insert(0, "/root/TRELLIS2")

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MIN_FREE_MIB = 20000

#: measurements accumulate here as they are taken, so a crash in a LATE stage
#: still yields the EARLY numbers.  The first run of this probe lost its whole
#: memory record to a Pillow error in the final export -- after the model had
#: already run.
PARTIAL: dict = {}


def gpu_used_mib(index: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits", "-i", str(index)],
        capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[0])


def gpu_free_mib(index: int) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits", "-i", str(index)],
        capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[0])


class Poller:
    """Peak `nvidia-smi` used-memory, sampled while the run proceeds."""

    def __init__(self, index: int, period: float = 0.5):
        self.index, self.period = index, period
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, gpu_used_mib(self.index))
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
    ap.add_argument("--pipeline-type", default="512",
                    choices=["512", "1024", "1024_cascade", "1536_cascade"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--image", default="/root/TRELLIS2/assets/example_image/T.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="/root/w5_trellis")
    ap.add_argument("--skip-glb", action="store_true",
                    help="stop after the mesh; the GLB stage is CPU-heavy and "
                         "its cost is a separate question from the model's")
    args = ap.parse_args()

    free = gpu_free_mib(args.gpu)
    if free < MIN_FREE_MIB:
        print("REFUSED: gpu %d has %d MiB free, need %d. Not starting a run that "
              "would OOM partway." % (args.gpu, free, MIN_FREE_MIB), flush=True)
        return 2
    print("gpu %d: %d MiB free at start" % (args.gpu, free), flush=True)

    os.makedirs(args.outdir, exist_ok=True)
    os.chdir("/root/TRELLIS2")
    stages, t_prev = {}, time.perf_counter()
    PARTIAL.update({"pipeline_type": args.pipeline_type, "gpu": args.gpu,
                    "free_at_start_mib": free, "stages_s": stages,
                    "out": os.path.join(args.outdir,
                                        "smoke_%s.json" % args.pipeline_type)})

    def mark(name):
        nonlocal t_prev
        now = time.perf_counter()
        stages[name] = round(now - t_prev, 2)
        t_prev = now
        print("[%s] %s %.2fs" % (args.pipeline_type, name, stages[name]), flush=True)

    with Poller(args.gpu) as poll:
        import torch
        from PIL import Image
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        mark("import")

        baseline = gpu_used_mib(args.gpu)
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        mark("from_pretrained")
        pipeline.cuda()
        torch.cuda.synchronize()
        after_weights = gpu_used_mib(args.gpu)
        mark("to_cuda")

        image = Image.open(args.image)
        mesh = pipeline.run(image, seed=args.seed,
                            pipeline_type=args.pipeline_type)[0]
        torch.cuda.synchronize()
        mark("run")

        verts = int(mesh.vertices.shape[0])
        faces = int(mesh.faces.shape[0])
        mesh.simplify(16777216)   # nvdiffrast limit, as example.py does
        torch.cuda.synchronize()
        mark("simplify")

        glb_bytes, texture_format, glb_error = None, None, None
        if not args.skip_glb:
            import o_voxel
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices, faces=mesh.faces,
                attr_volume=mesh.attrs, coords=mesh.coords,
                attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=1000000, texture_size=4096,
                remesh=True, remesh_band=1, remesh_project=0, verbose=False)
            mark("to_glb")
            path = os.path.join(args.outdir, "sample_%s.glb" % args.pipeline_type)
            # this env's Pillow has a broken webp plugin (`PIL._webp` with no
            # `HAVE_WEBPANIM`), which `example.py`'s `extension_webp=True` walks
            # straight into.  PNG textures are larger but they are textures; the
            # fallback is recorded rather than silently substituted.
            try:
                glb.export(path, extension_webp=True)
                texture_format = "webp"
            except Exception as exc:  # noqa: BLE001
                glb_error = "%s: %s" % (type(exc).__name__, exc)
                glb.export(path)
                texture_format = "png"
            glb_bytes = os.path.getsize(path)
            mark("export")

        torch_alloc = torch.cuda.max_memory_allocated(args.gpu) / 2**20
        torch_res = torch.cuda.max_memory_reserved(args.gpu) / 2**20

    rec = {"pipeline_type": args.pipeline_type, "gpu": args.gpu,
           "image": args.image, "seed": args.seed,
           "free_at_start_mib": free,
           "baseline_mib": baseline, "after_weights_mib": after_weights,
           "weights_mib": after_weights - baseline,
           "peak_nvidia_smi_mib": poll.peak,
           "peak_torch_allocated_mib": round(torch_alloc, 1),
           "peak_torch_reserved_mib": round(torch_res, 1),
           "stages_s": stages, "total_s": round(sum(stages.values()), 2),
           "mesh_vertices": verts, "mesh_faces": faces,
           "glb_bytes": glb_bytes, "texture_format": texture_format,
           "glb_webp_error": glb_error}
    out = os.path.join(args.outdir, "smoke_%s.json" % args.pipeline_type)
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    print("wrote %s" % out, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        PARTIAL["error"] = "%s: %s" % (type(exc).__name__, exc)
        p = PARTIAL.get("out", "/root/w5_trellis/partial.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            json.dump(PARTIAL, fh, indent=1)
        print("stage failed; wrote what was measured to %s" % p, flush=True)
        raise
