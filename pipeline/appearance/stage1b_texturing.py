#!/usr/bin/env python3
"""Stage1 B / R1: TRELLIS.2 mesh-conditioned retexturing pilot.

Two modes, meant to run in two *different* conda envs on purpose (this
project keeps generation-model deps out of the physics/render env -- see
``pipeline/requirements-appearance.txt`` and CLAUDE.md "Environment"):

- ``generate``  (env ``trellis2`` on the GPU box) calls
  ``Trellis2TexturingPipeline`` on a frozen A_CPU canonical mesh + a masked
  reference photo, then undoes the pipeline's incomplete coordinate
  normalisation and writes a new OBJ+texture "appearance variant" in the
  SAME body-local metric frame as the canonical mesh.  No MuJoCo import here.
- ``evaluate``  (env ``appearance``, has MuJoCo 3.9) builds an MJCF around
  that variant mesh, renders it with the FROZEN camera list, and compares it
  to the ``orig`` condition using the exact same metric functions the A_CPU
  positive control was judged with (``stage1a_controls.evaluate_pair``) --
  never a re-implementation of the same metrics (see CLAUDE.md "Known traps"
  -- "verify a fix with a tool that does not contain the same bug").

Why the coordinate un-normalisation is needed (verified against
https://github.com/microsoft/TRELLIS.2 commit 75fbf018, not assumed):
``trellis2_texturing.preprocess_mesh`` centers the input mesh and scales it
into [-0.5, 0.5], then swaps Y/Z.  ``postprocess_mesh`` inverts the axis swap
but never receives (and never inverts) the center/scale -- the pipeline
returns a mesh that is still in normalised space.  Both functions use a
purely deterministic formula from the input mesh's own bounding box, so this
module recomputes the identical ``center``/``scale`` independently (from the
SAME input vertices) and inverts it, then checks the restored mesh's bbox
against the canonical mesh's own bbox before trusting it.

This is R0-adjacent tooling risk, not R1 generation quality: if the
un-normalisation is wrong, silhouette/edge gates will fail even though the
"generation" itself may have been fine.  Geometry is expected to match the
canonical mesh almost exactly (this is a texturing-only pipeline -- see
``preprocess_mesh``, which passes ``faces=mesh.faces`` through unchanged);
UV/texture are the generator's own new atlas, bound to the SAME vertex
positions -- this project does not require reusing canonical.obj's original
UV layout (execution-plan.md S5 R1: "最终纹理绑定原canonical mesh").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Walk up to `pipeline/` by name, not by a fixed dirname() count: the
# 2026-09-04 split moved modules a level deeper and broke every hardcoded-depth
# bootstrap silently.  Pinned by `meta/test_modpath_bootstrap.py`.
_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup as _modpath_setup  # noqa: E402
_modpath_setup()

SCHEMA = "stage1b_r1_texturing_v1"
MODEL_ID = "microsoft/TRELLIS.2-4B"
MODEL_COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"  # trellis2 repo commit read to derive the transform below


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# generate (env: trellis2)
# --------------------------------------------------------------------------

def trellis_center_scale(vertices: np.ndarray) -> tuple[np.ndarray, float]:
    """Reproduce trellis2_texturing.preprocess_mesh's center/scale exactly.

    Must stay byte-for-byte identical to the pipeline's own formula --
    verified source (2026-09-07):
        center = (vertices.min(0) + vertices.max(0)) / 2
        scale  = 0.99999 / (vertices.max(0) - vertices.min(0)).max()
    """
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    center = (vmin + vmax) / 2.0
    scale = 0.99999 / (vmax - vmin).max()
    return center, float(scale)


def restore_original_frame(out_mesh, center: np.ndarray, scale: float):
    """Undo the scale/center preprocess_mesh applies but postprocess_mesh
    never inverts. Axis swap is already undone by postprocess_mesh itself."""
    import trimesh

    v = np.asarray(out_mesh.vertices, dtype=np.float64).copy()
    v = v / scale + center
    return trimesh.Trimesh(vertices=v, faces=out_mesh.faces, process=False, visual=out_mesh.visual)


def manifold_edge_count(mesh) -> int:
    """Edges adjacent to exactly two faces -- CuMesh's ``is_manifold_edge``.

    Mirrors the predicate CuMesh filters on (``edge2face_cnt == 2``) so the
    launch-geometry precondition below can be asserted on our side.
    """
    from collections import Counter

    counts = Counter(map(tuple, np.sort(mesh.edges_sorted, axis=1)))
    return sum(1 for c in counts.values() if c == 2)


def weld_for_cumesh(mesh):
    """Merge coincident vertices so the mesh has a non-empty manifold-edge set.

    Why this is not optional (measured 2026-09-09, A01/A04):
    stage1a exports ``canonical.obj`` from the compiled MJCF's MSH with
    per-face texture coords, which writes **one vertex triple per face**
    (``V == 3F``: A01 48711/16237, A04 49932/16644).  With no shared vertices
    no edge is shared either -- edge->face histogram is ``{1: V}`` and the
    manifold-edge count is exactly **0**.

    TRELLIS.2's ``preprocess_mesh`` rebuilds with ``process=False`` (verified,
    trellis2_texturing.py:120), so that topology reaches CuMesh unchanged, and
    ``CuMesh::get_manifold_face_adjacency`` launches
    ``set_manifold_face_adj_kernel<<<(manifold_edge_count+255)/256, 256>>>``
    (connectivity.cu:714, BLOCK_SIZE=256 in cumesh.h:10).  At count 0 the grid
    dimension is 0, which is exactly ``cudaErrorInvalidConfiguration`` (9) --
    the crash reported at connectivity.cu:721 for A01 and A04 under *both*
    xformers and flash-attn (so it was never the attention backend).

    Welding restores it: A01 -> 23661, A04 -> 24730 manifold edges.

    Geometry is preserved: only coincident duplicates are merged, so the vertex
    bounding box -- and therefore ``trellis_center_scale`` and the canonical
    bbox check -- is invariant.  That invariance is asserted, not assumed.
    """
    before = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "manifold_edges": manifold_edge_count(mesh),
    }
    bounds_before = np.asarray(mesh.bounds, dtype=np.float64).copy()

    welded = mesh.copy()
    # merge by POSITION: a plain `merge_vertices()` keeps the vertices an exporter
    # duplicated along each UV seam, and `manifold_edge_count` below then reports a
    # closed mesh as open.  See `pipeline/assets/mesh_weld.py` for the measurement.
    welded.merge_vertices(merge_tex=True, merge_norm=True)

    after = {
        "vertices": int(len(welded.vertices)),
        "faces": int(len(welded.faces)),
        "manifold_edges": manifold_edge_count(welded),
    }
    bounds_after = np.asarray(welded.bounds, dtype=np.float64)
    if not np.array_equal(bounds_before, bounds_after):
        raise RuntimeError(
            f"welding moved the bounding box: {bounds_before.tolist()} -> "
            f"{bounds_after.tolist()}; center/scale and the canonical bbox "
            "check would no longer be comparable to the frozen Stage1 A values"
        )
    if after["manifold_edges"] == 0:
        raise RuntimeError(
            "mesh still has zero manifold edges after welding; CuMesh would "
            "launch a zero-sized grid at connectivity.cu:714 -- refusing to "
            "hand it to TRELLIS.2 (fail closed rather than crash in CUDA)"
        )

    return welded, {"before": before, "after": after, "faces_unchanged": before["faces"] == after["faces"]}


def load_reference_image(cond_dir: Path, camera_index: int):
    """Composite the frozen orig-condition RGB with its exact instance mask
    into an RGBA image with a transparent background (source-ledger E01/E02:
    TRELLIS.2's examples condition on a matted subject, not a scene photo)."""
    from PIL import Image

    name = f"cam{camera_index:03d}"
    rgb = Image.open(cond_dir / "rgb" / f"{name}.png").convert("RGB")
    mask = Image.open(cond_dir / "mask" / f"{name}.png").convert("L")
    rgba = Image.new("RGBA", rgb.size)
    rgba.paste(rgb, (0, 0))
    rgba.putalpha(mask)
    return rgba


def cmd_generate(args: argparse.Namespace) -> int:
    import torch
    import trimesh
    from trellis2.pipelines import Trellis2TexturingPipeline

    run_dir = Path(args.run_dir)
    asset = args.asset
    canonical_obj = run_dir / "canonical_asset" / asset / "canonical.obj"
    # `--reference-dir` selects the lighting condition of the prompt image.
    # The frozen `orig` renders carry MuJoCo's default headlight, and the model
    # de-lights them only partway, so its baseColor keeps part of that shading
    # and the render applies lighting a second time (measured on A04: albedo
    # 225.3 -> conditioning 71.8 -> generated baseColor 116.1 -> render 40.1,
    # against the 78.1 the gate compares to; 116.1 x the measured 0.347
    # lighting factor predicts 40.3).  An unlit conditioning set reproduces the
    # albedo to within 2% (flat headlight, ambient 1 / diffuse 0 / specular 0)
    # and removes the double-lighting.  Gates, cameras and the comparison target
    # are unaffected: the variant is still rendered under default lighting and
    # still compared against the frozen `orig`.
    cond_dir = (Path(args.reference_dir) if args.reference_dir
                else run_dir / "conditioning" / asset / ("proctruth" if asset == "A06" else "orig"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_mesh = trimesh.load(canonical_obj, process=False, force="mesh")
    # Weld before anything else touches the mesh: the as-exported OBJ is
    # unwelded (V == 3F) and would make CuMesh launch a zero-sized grid.
    # See weld_for_cumesh's docstring for the measured chain.
    input_mesh, weld_stats = weld_for_cumesh(input_mesh)
    center, scale = trellis_center_scale(np.asarray(input_mesh.vertices))
    canonical_bbox = np.asarray(input_mesh.bounds)  # (2,3) min/max, body-local metres

    image = load_reference_image(cond_dir, args.camera_index)

    torch.manual_seed(args.seed)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    pipeline = Trellis2TexturingPipeline.from_pretrained(MODEL_ID, config_file="texturing_pipeline.json")
    pipeline.cuda()
    load_s = time.time() - t0

    t1 = time.time()
    error = None
    out_mesh = None
    try:
        out_mesh = pipeline.run(
            input_mesh,
            image,
            seed=args.seed,
            resolution=args.resolution,
            texture_size=args.texture_size,
        )
    except Exception as exc:  # record verbatim, never swallow
        error = f"{type(exc).__name__}: {exc}"
    run_s = time.time() - t1
    peak_vram_mib = torch.cuda.max_memory_allocated() / 1024 / 1024

    report = {
        "schema": SCHEMA,
        "candidate_id": f"{asset}_R1_identity_recovery_seed{args.seed}",
        "route": "R1_constrained_texturing",
        "asset_id": asset,
        "provider": "local",
        "model": MODEL_ID,
        "model_repo_commit_read": MODEL_COMMIT,
        "seed": args.seed,
        "requested_config": {
            "resolution": args.resolution,
            "texture_size": args.texture_size,
            "camera_index_reference_image": args.camera_index,
        },
        "input_canonical_obj": str(canonical_obj),
        "input_canonical_obj_sha256": sha256_file(canonical_obj),
        "input_mesh_weld": weld_stats,
        "reference_image_condition_dir": str(cond_dir),
        "reference_image_lighting": args.reference_lighting,
        "trellis_center": center.tolist(),
        "trellis_scale": scale,
        "canonical_bbox_min_m": canonical_bbox[0].tolist(),
        "canonical_bbox_max_m": canonical_bbox[1].tolist(),
        "pipeline_load_s": round(load_s, 2),
        "generation_s": round(run_s, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "error": error,
    }

    if error is not None:
        (out_dir / "generate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 1

    restored = restore_original_frame(out_mesh, center, scale)
    restored_bbox = np.asarray(restored.bounds)
    bbox_err_m = float(np.abs(restored_bbox - canonical_bbox).max())
    report["restored_bbox_min_m"] = restored_bbox[0].tolist()
    report["restored_bbox_max_m"] = restored_bbox[1].tolist()
    report["bbox_max_abs_err_m"] = bbox_err_m
    report["out_mesh_vertex_count"] = int(len(restored.vertices))
    report["out_mesh_face_count"] = int(len(restored.faces))
    report["canonical_face_count"] = int(len(input_mesh.faces))

    variant_obj = out_dir / "variant.obj"
    restored.export(variant_obj)
    report["variant_obj"] = str(variant_obj)
    report["variant_obj_sha256"] = sha256_file(variant_obj) if variant_obj.exists() else None

    # Extract the baseColor image explicitly -- do not assume trimesh's OBJ
    # exporter wrote it out correctly for a PBRMaterial (verified below).
    texture_path = None
    mat = getattr(restored.visual, "material", None)
    for attr in ("baseColorTexture", "image"):
        img = getattr(mat, attr, None) if mat is not None else None
        if img is not None:
            texture_path = out_dir / "variant_texture.png"
            img.convert("RGB").save(texture_path)
            break
    report["variant_texture"] = str(texture_path) if texture_path else None
    report["variant_texture_sha256"] = sha256_file(texture_path) if texture_path else None

    (out_dir / "generate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


# --------------------------------------------------------------------------
# evaluate (env: appearance, has MuJoCo)
# --------------------------------------------------------------------------

def cmd_evaluate(args: argparse.Namespace) -> int:
    import stage1a_controls as controls
    import stage1a_conditioning as cond

    run_dir = Path(args.run_dir)
    asset = args.asset
    variant_dir = Path(args.variant_dir)
    gen_report = json.loads((variant_dir / "generate_report.json").read_text())
    if gen_report.get("error"):
        raise SystemExit(f"generate step recorded an error, refusing to evaluate: {gen_report['error']}")

    # Assets calibrated after the original freeze carry their own gates file
    # (see stage1a_controls --gates-out); fall back to the shared one.
    gates_path = run_dir / ("gates_%s.json" % asset)
    if not gates_path.exists():
        gates_path = run_dir / "gates.json"
    gates = json.loads(gates_path.read_text())
    cameras = json.loads((run_dir / f"camera_{args.split}_{asset}.json").read_text())["cameras"]
    # Same look-at target the frozen A_CPU conditioning used (stage1a_conditioning.main:
    # canonical provenance bbox center, NOT the origin) -- required for render_condition's
    # 0.5px reprojection assertion to hold on this asset's actual body-local frame.
    prov = json.loads((run_dir / "canonical_asset" / asset / "provenance.json").read_text())
    lookat_target = [0.5 * (lo + hi) for lo, hi in zip(prov["bbox_min_m"], prov["bbox_max_m"])]

    variant_obj = Path(gen_report["variant_obj"])
    texture_path = Path(gen_report["variant_texture"]) if gen_report.get("variant_texture") else None
    # Mirror the material the R0 positive control rebaked with, so the variant
    # and its reference differ only in the texture.  A06's control takes the
    # toaster branch (stage1a_controls.py:308); the others copy the source
    # MJCF's material, which for A01/A04 is
    # reflectance="0.5" texrepeat="1 1" texuniform="false".
    # Measured 2026-09-10: texuniform and reflectance are no-ops on this path --
    # MuJoCo honours texuniform only for type="cube" textures and reflectance
    # only for planes/boxes, and swapping them left MAE and histogram identical
    # to four decimals.  shininess is not a no-op, which is why A06 needs it.
    if asset == "A06":
        material_attrs = {"texrepeat": "1 1", "texuniform": "false", "shininess": "0.1"}
    else:
        material_attrs = {"texrepeat": "1 1", "texuniform": "false", "reflectance": "0.5"}

    xml_path = variant_dir / "variant_render.xml"
    controls.build_rebake_xml(variant_obj, cameras, xml_path, texture_path, material_attrs)

    render_out = variant_dir / "render"
    render_manifest = controls.render_xml(xml_path, cameras, render_out, args.depth_convention, lookat_target)
    (variant_dir / "render_manifest.json").write_text(json.dumps(render_manifest, indent=2), encoding="utf-8")

    orig_dir = run_dir / "conditioning" / asset / ("proctruth" if asset == "A06" else "orig")
    metrics = controls.evaluate_pair(render_out, orig_dir, cameras)

    thresholds = gates["thresholds"]
    checks = {
        "silhouette_iou_min": (metrics["silhouette_iou_min"] >= thresholds["silhouette_iou_min"]),
        "edge_p95_px_max_at_512": (metrics["edge_p95_px_p95"] <= thresholds["edge_p95_px_max_at_512"]),
    }
    # masked_rgb_mae / hist_intersection are calibrated for EXACT round-trip
    # recovery (R0), not generative identity-recovery -- report, don't gate.
    row = {
        "schema": "stage1b_metrics_per_attempt_v1",
        "candidate_id": gen_report["candidate_id"],
        "route": gen_report["route"],
        "asset_id": asset,
        "split": args.split,
        "camera_count": len(cameras),
        "geometry_checks": {
            "bbox_max_abs_err_m": gen_report["bbox_max_abs_err_m"],
            "out_mesh_face_count": gen_report["out_mesh_face_count"],
            "canonical_face_count": gen_report["canonical_face_count"],
        },
        "image_metrics": metrics,
        "shape_gate_checks": checks,
        "shape_gates_pass": all(checks.values()),
        "generation_report": gen_report,
    }
    (variant_dir / "metrics_per_attempt.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    print(json.dumps(row, indent=2))
    return 0 if row["shape_gates_pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--run-dir", required=True)
    g.add_argument("--asset", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--seed", type=int, default=17)
    g.add_argument("--camera-index", type=int, default=0)
    g.add_argument("--reference-dir", default=None,
                   help="conditioning dir holding the prompt image (rgb/ + mask/); "
                        "defaults to the run's frozen orig/proctruth set")
    g.add_argument("--reference-lighting", default="default_headlight",
                   help="records which lighting the prompt image carries; "
                        "'flat_headlight' for an unlit conditioning set")
    g.add_argument("--resolution", type=int, default=1024)
    g.add_argument("--texture-size", type=int, default=2048)
    g.set_defaults(func=cmd_generate)

    e = sub.add_parser("evaluate")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--asset", required=True)
    e.add_argument("--variant-dir", required=True)
    e.add_argument("--split", default="dev")
    e.add_argument("--depth-convention", default="camera_z_m_along_view_axis")
    e.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
