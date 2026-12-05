#!/usr/bin/env python3
"""S1 to S4 for a whole family of assets, one stage at a time.

W5 built one dual-face asset end to end.  Every step of it lived in a script
under ``/root`` with the asset id, the run directory and the box's own paths
written into the source -- eleven files for one object.  Fourteen objects that
way is not fourteen times the work, it is fourteen times the number of places a
path can be wrong, and the failures are silent: a stale run directory renders
the previous asset's cameras, a hardcoded ``G01`` fits the wrong split.

So the batch is this one entry point, and everything it needs comes from
arguments: ``--inventory`` says which assets exist and where their sources are,
``--run-dir`` says where the outputs go, ``--assets`` which subset to do.  The
only path resolved from the environment is ``pipeline/`` itself, through
``_modpath.setup_remote()``.

FOUR STAGES, RUN SEPARATELY, BECAUSE THE ENVIRONMENTS CANNOT BE MERGED.
This is the constraint the plan records as risk 13, and it is why this is a
``--stage`` flag rather than one pass:

    import       S1  MuJoCo + numpy            any env with mujoco
    physics      S2  trimesh + CoACD           `rlinf-train` on this box
    appearance   S3  gsplat + torch CUDA       `appearance` on this box
    package      S4  hashes + MuJoCo compile   any env with mujoco

Each stage writes ``<run-dir>/batch/<stage>.json``: one row per asset, with
``ok`` and either the outputs or the exception.  A later stage reads the
earlier one's rows and refuses to run for an asset that has not passed it, so a
missing prerequisite is a message rather than a KeyError.  Re-running a stage
skips assets already marked ok unless ``--force``, because these are hours of
GPU and a batch that cannot be resumed will not be finished.

One asset's failure never stops the batch: the exception is recorded and the
next asset starts.  A batch that aborts on the first bad asset tells you about
that asset and nothing about the other thirteen.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

_p = os.path.abspath(__file__)
while os.path.basename(_p) != "pipeline" and _p != "/":
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _modpath import setup_remote  # noqa: E402

PIPELINE_ROOT = setup_remote()

STAGES = ("import", "physics", "appearance", "package")

#: Voxel divisions of the object's own bbox diagonal for the watertight repair.
#: W5 measured 1/256 at 0.55 mm mean deviation on a 150 mm box and about 0.3 mm
#: on the 83 mm can; finer costs CoACD time for no measured gain.
VOXEL_DIV = 256
#: CoACD settings W4d chose for A07 against this repo's own cavity gate.
COACD_ARGS = ("--threshold", "0.02", "--real-metric", "--no-merge")
#: Dense training set size, inside the 200-500 band the手册 names.
DENSE_VIEWS = 300
#: Iterations for the released fit.  W5 measured 2000 vs 8333 on G01 as
#: +0.30 dB; 8333 is the "@8k-match" row the S3 record reports.
FIT_ITERS = 8333
MAX_POINTS = 150_000


# --------------------------------------------------------------------------- #
# batch bookkeeping
# --------------------------------------------------------------------------- #
def stage_path(run_dir: Path, stage: str) -> Path:
    return run_dir / "batch" / f"{stage}.json"


def load_stage(run_dir: Path, stage: str) -> dict:
    p = stage_path(run_dir, stage)
    if not p.is_file():
        return {}
    return {r["asset_id"]: r for r in json.loads(p.read_text(encoding="utf-8"))["assets"]}


def save_stage(run_dir: Path, stage: str, rows: dict) -> Path:
    """Merge into whatever is on disk, then write.

    Two processes running disjoint halves of a batch on two GPUs share this
    file.  An earlier version loaded it once at start and rewrote it whole, so
    whichever half finished second wrote its seven rows over the other's seven:
    fourteen fits on disk and a stage file claiming seven.  Re-reading here
    makes the unit of overwrite one asset instead of the whole batch.  It is
    not a lock -- two processes writing the SAME asset still race -- but the
    batch never splits an asset across processes.
    """
    p = stage_path(run_dir, stage)
    p.parent.mkdir(parents=True, exist_ok=True)
    merged = load_stage(run_dir, stage)
    merged.update(rows)
    rows = merged
    payload = {
        "schema": "gen2sim2real_batch_stage_v1",
        "stage": stage,
        "pipeline_root": PIPELINE_ROOT,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": sum(1 for r in rows.values() if r.get("ok")),
        "failed": sum(1 for r in rows.values() if not r.get("ok")),
        "assets": [rows[k] for k in sorted(rows)],
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def require_stage(run_dir: Path, stage: str, asset_id: str) -> dict:
    rows = load_stage(run_dir, stage)
    row = rows.get(asset_id)
    if row is None or not row.get("ok"):
        raise RuntimeError(
            f"{asset_id}: stage {stage!r} has not passed for this asset "
            f"({'no row' if row is None else row.get('error', 'not ok')})")
    return row


def run_over_assets(run_dir, stage, ids, fn, force):
    rows = load_stage(run_dir, stage)
    done = 0
    for aid in ids:
        if rows.get(aid, {}).get("ok") and not force:
            print(f"[{stage}] {aid}: already ok, skipping", flush=True)
            continue
        t0 = time.time()
        try:
            out = fn(aid)
            rows[aid] = {"asset_id": aid, "ok": True, "seconds": round(time.time() - t0, 1), **out}
            print(f"[{stage}] {aid}: ok in {rows[aid]['seconds']}s", flush=True)
        except Exception as exc:
            rows[aid] = {"asset_id": aid, "ok": False, "seconds": round(time.time() - t0, 1),
                         "error": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc()[-2000:]}
            print(f"[{stage}] {aid}: FAILED {rows[aid]['error']}", flush=True)
        done += 1
        save_stage(run_dir, stage, rows)
    p = save_stage(run_dir, stage, rows)
    rows = load_stage(run_dir, stage)
    ok = sum(1 for r in rows.values() if r.get("ok"))
    print(f"[{stage}] {ok}/{len(rows)} assets ok ({done} attempted here) -> {p}", flush=True)
    mine = [a for a in ids if not rows.get(a, {}).get("ok")]
    return 0 if not mine else 1


# --------------------------------------------------------------------------- #
# S1 import
# --------------------------------------------------------------------------- #
def stage_import(run_dir: Path, inventory_path: Path, ids, force: bool) -> int:
    import stage1a_asset_import as imp

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))

    def one(aid):
        # The module's own main() is reused per asset rather than reimplemented:
        # it owns the merge into import_report.json, and a batch that keeps its
        # own copy of that logic is a batch whose report drifts from the
        # single-asset path's.
        argv = sys.argv
        sys.argv = ["stage1a_asset_import.py", "--inventory", str(inventory_path),
                    "--run-dir", str(run_dir), "--assets", aid]
        try:
            rc = imp.main()
        finally:
            sys.argv = argv
        if rc != 0:
            raise RuntimeError(f"stage1a_asset_import returned {rc}")
        report = json.loads((run_dir / "import_report.json").read_text(encoding="utf-8"))
        row = next(r for r in report["assets"] if r["asset_id"] == aid)
        return {"canonical_obj": row["canonical_obj"], "faces": row["face_count"],
                "bbox_diag_m": row["bbox_diag_m"],
                "simulated_mass_kg": row.get("simulated_mass_kg"),
                "identity_bridge": row.get("canonical_matches_candidate_hash"),
                "canonical_geometry_hash": row["canonical_geometry_hash"]}

    missing = [a for a in ids if a not in {e["id"] for e in inventory["assets"]}]
    if missing:
        raise SystemExit(f"{inventory_path} has no entry for {missing}")
    return run_over_assets(run_dir, "import", ids, one, force)


# --------------------------------------------------------------------------- #
# S2 physics face
# --------------------------------------------------------------------------- #
def watertight(mesh, div: int):
    """Voxelise, fill SOLID, re-surface.

    ``method="base"`` matters: trimesh's default fill is ``holes``, which on a
    defect-heavy mesh fills nothing and returns a one-voxel SHELL -- watertight,
    passing every topology check, and ten times too small in volume.  The volume
    gate below is what catches that, because ``is_watertight`` will not.
    """
    import numpy as np

    pitch = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) / div
    surface = mesh.voxelized(pitch=pitch)
    vg = mesh.voxelized(pitch=pitch).fill(method="base")
    out = vg.marching_cubes
    out.apply_transform(vg.transform)  # marching_cubes returns GRID INDICES
    bbox = float(np.prod(mesh.bounds[1] - mesh.bounds[0]))
    frac = float(abs(out.volume) / bbox) if bbox > 0 else 0.0
    info = {"pitch_m": pitch, "surface_voxels": int(surface.filled_count),
            "filled_voxels": int(vg.filled_count), "volume_fraction_of_bbox": frac}
    if vg.filled_count <= surface.filled_count * 1.05 or frac < 0.15:
        raise RuntimeError(
            "fill produced a shell, not a solid: %d filled against %d surface voxels, "
            "%.1f%% of the bounding box" % (vg.filled_count, surface.filled_count, frac * 100))
    return out, info


def largest_component(mesh):
    """Keep the biggest connected component.

    The voxel repair leaves interior specks -- 281 of them on the generated can,
    0.105% of the volume, every one inside the main body.  They change no CoACD
    hull (measured bit-identical) but a slicer meeting interior debris does
    something unpredictable, and a face count that is mostly debris is a lie
    about the mesh.
    """
    import numpy as np

    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh, {"components": len(parts), "kept_volume_fraction": 1.0}
    vols = [abs(float(p.volume)) for p in parts]
    k = int(np.argmax(vols))
    return parts[k], {"components": len(parts),
                      "kept_volume_fraction": float(vols[k] / max(sum(vols), 1e-12))}


def stage_physics(run_dir: Path, inventory_path: Path, ids, force: bool) -> int:
    import trimesh

    inventory = {e["id"]: e for e in
                 json.loads(inventory_path.read_text(encoding="utf-8"))["assets"]}
    from libero_asset_mass import simulated_mass_kg
    import mesh_weld

    def one(aid):
        imp_row = require_stage(run_dir, "import", aid)
        canonical = Path(imp_row["canonical_obj"])
        out_dir = run_dir / "physics" / aid
        out_dir.mkdir(parents=True, exist_ok=True)

        # `mesh_weld.load_welded` merges by POSITION.  A plain `merge_vertices()` keeps
        # the vertices an exporter duplicated along every UV seam, so a closed mesh
        # reports itself open: 0 of 40 LIBERO meshes read as watertight that way against
        # 26 of 40 under this weld (`w5e…/data/libero47_weld.json`).  Everything below
        # decides from `is_watertight` and `euler_number`, so the weld comes first.
        raw = mesh_weld.load_welded(canonical)
        rec = {"source": str(canonical),
               "raw": {"faces": int(len(raw.faces)), "watertight": bool(raw.is_watertight),
                       "euler": int(raw.euler_number),
                       **{k: v for k, v in mesh_weld.topology(raw).items()
                          if k in ("boundary_edges", "nonmanifold_edges")}},
               "extents_mm": [float(v) * 1000 for v in (raw.bounds[1] - raw.bounds[0])]}

        wt, fill_info = watertight(raw, VOXEL_DIV)
        wt, comp_info = largest_component(wt)
        if not wt.is_watertight:
            raise RuntimeError("repair did not produce a watertight mesh")
        rec["repaired"] = {"faces": int(len(wt.faces)), "watertight": True,
                           "euler": int(wt.euler_number),
                           "volume_cm3": float(abs(wt.volume) * 1e6),
                           **fill_info, **comp_info}
        solid = out_dir / "canonical_solid.obj"
        wt.export(solid)

        coacd_root = out_dir / "coacd"
        cmd = [sys.executable, str(Path(PIPELINE_ROOT) / "assets" / "coacd_asset_pipeline.py"),
               "--input", str(solid), "--output-root", str(coacd_root), *COACD_ARGS]
        t = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError("coacd_asset_pipeline failed: %s"
                               % (res.stderr[-600:] or res.stdout[-600:]))
        hulls = sorted(str(h) for h in coacd_root.rglob("part_*.obj"))
        if not hulls:
            raise RuntimeError("coacd produced no hull parts")
        rec["coacd"] = {"seconds": round(time.time() - t, 1), "hulls": len(hulls),
                        "args": list(COACD_ARGS)}

        # Mass is the benchmark's, measured the way a task scene measures it.
        # Inertia is the SOLID's own, rescaled to that mass: the repaired mesh is
        # watertight, so its moment of inertia is a real one, while the source
        # canonical's is a divergence integral over an open surface.
        mass = simulated_mass_kg(inventory[aid]["mjcf_path"])
        import numpy as np
        inertia = wt.moment_inertia * (mass["mass_kg"] / max(abs(wt.mass), 1e-12))
        rec["inertial"] = {
            "mass_kg": mass["mass_kg"],
            "mass_source": "libero_asset_mass.simulated_mass_kg of %s" % inventory[aid]["mjcf_path"],
            "mass_standalone_kg": mass["standalone_mass_kg"],
            "com_m": [float(v) for v in wt.center_mass],
            "inertia_full": [float(inertia[0, 0]), float(inertia[1, 1]), float(inertia[2, 2]),
                             float(inertia[0, 1]), float(inertia[0, 2]), float(inertia[1, 2])],
            "inertia_diag_kg_m2": [float(max(v, 1e-12))
                                   for v in np.linalg.eigvalsh((inertia + inertia.T) / 2)],
            "inertia_source": "repaired watertight mesh, rescaled to the simulated mass",
        }
        (out_dir / "physics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return {"solid": str(solid), "hulls": hulls, "hull_count": len(hulls),
                "mass_kg": mass["mass_kg"], "volume_cm3": rec["repaired"]["volume_cm3"],
                "components": comp_info["components"],
                "report": str(out_dir / "physics.json")}

    return run_over_assets(run_dir, "physics", ids, one, force)


# --------------------------------------------------------------------------- #
# S3 appearance face
# --------------------------------------------------------------------------- #
def dense_plan(run_dir: Path, asset_id: str, count: int = DENSE_VIEWS) -> Path:
    """A dense training camera set, per 流程手册 4.1 (200-500 views around the object).

    Same ``look_at_c2w``, intrinsics and conventions as the frozen plan -- this
    densifies that rig rather than replacing it -- and it closes the three gaps
    the frozen 72 leaves: count 72 -> 300, elevation 35-85 deg (all above the
    equator, so the test split's polar 95 was extrapolation) -> 25-105, and a
    single radius shell -> 0.8-1.25x of it.  dev and test are untouched, so the
    evaluation is unchanged and the training set is the only variable.
    """
    import numpy as np
    import stage1a_camera_plan as plan

    prov = json.loads((run_dir / "canonical_asset" / asset_id / "provenance.json")
                      .read_text(encoding="utf-8"))
    bmin = np.array(prov["bbox_min_m"], float)
    bmax = np.array(prov["bbox_max_m"], float)
    centre = 0.5 * (bmin + bmax)
    base_r = plan.DIST_FACTOR * float(np.linalg.norm(bmax - bmin))

    golden = math.pi * (3.0 - math.sqrt(5.0))
    cams = []
    for i in range(count):
        t = (i + 0.5) / count
        polar = 25.0 + 80.0 * t
        az = math.degrees((i * golden) % (2 * math.pi))
        radius = base_r * (0.8 + 0.45 * ((i * 7) % count) / count)
        pr, azr = math.radians(polar), math.radians(az)
        eye = centre + radius * np.array(
            [math.sin(pr) * math.cos(azr), math.sin(pr) * math.sin(azr), math.cos(pr)])
        cams.append({
            "camera_index": 1000 + i,            # disjoint from the frozen ids
            "split": "traindense", "tag": "dense_polar%.1f_az%.1f" % (polar, az),
            "width": plan.WIDTH, "height": plan.HEIGHT,
            "vertical_fov_degrees": plan.FOVY_DEG,
            "near_m": plan.NEAR_M, "far_m": plan.FAR_M,
            "camera_convention": plan.CONVENTION,
            "raster_convention": "top_left_hwc_uint8",
            "T_world_camera": [[float(v) for v in row] for row in plan.look_at_c2w(eye, centre)],
            "orbit_radius_m": float(radius),
            "focal_px": float(0.5 * plan.HEIGHT / math.tan(math.radians(plan.FOVY_DEG) * 0.5)),
        })
    out = run_dir / ("camera_traindense_%s.json" % asset_id)
    out.write_text(json.dumps({
        "schema": "stage1a_camera_plan_v1", "convention": plan.CONVENTION,
        "split": "traindense", "count": count,
        "note": "dense S3 training set; dev/test unchanged so the fit is the only variable",
        "polar_range_deg": [25.0, 105.0],
        "radius_range_m": [base_r * 0.8, base_r * 1.25],
        "cameras": cams}, indent=2), encoding="utf-8")
    return out


def dense_render(run_dir: Path, asset_id: str, inventory: dict, depth_convention: str) -> Path:
    """Ground truth for the dense set, on CPU MuJoCo.

    CPU on purpose: the fit is scored against the frozen CPU-rendered test
    split, and MJWarp differs from it by a masked MAE of 10.2/255 with no
    brightness bias.  Training on one renderer and scoring against the other
    injects that difference straight into the result.
    """
    import numpy as np
    import mujoco
    import stage1a_conditioning as cond

    prov = json.loads((run_dir / "canonical_asset" / asset_id / "provenance.json")
                      .read_text(encoding="utf-8"))
    centre = 0.5 * (np.array(prov["bbox_min_m"], float) + np.array(prov["bbox_max_m"], float))
    cams = json.loads((run_dir / ("camera_traindense_%s.json" % asset_id))
                      .read_text(encoding="utf-8"))["cameras"]
    mjcf = Path(inventory[asset_id]["mjcf_path"])
    if not mjcf.is_file():
        raise RuntimeError("inventory MJCF is missing: %s" % mjcf)
    out = run_dir / "conditioning_dense" / asset_id / "orig"
    out.mkdir(parents=True, exist_ok=True)
    xml_path = out / "model.xml"
    cond.make_condition_xml(mjcf, "orig", cams, xml_path,
                            base_body_name=prov.get("base_body_name"))
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    mask_ids = [g for g in range(model.ngeom)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    if not mask_ids:
        raise RuntimeError("no mesh geom to mask in the conditioning model")
    cond.render_condition(xml_path, cams, out, mask_ids, depth_convention, centre)
    return out


def fit_and_save(run_dir: Path, asset_id: str, out_npz: Path, iters: int) -> dict:
    """The released fit: same init and optimiser as the S3 comparison, dense set.

    Scored on the frozen test split, so the number in the package's QA is the
    number for the artifact the package ships -- not one copied from a sweep
    that fitted something else.
    """
    import numpy as np
    import torch
    from PIL import Image
    from skimage.metrics import structural_similarity
    import stage1a_gs_r0 as gs

    gs.ensure_gsplat_cuda()
    dev = gs.DEVICE
    payload = json.loads((run_dir / ("camera_traindense_%s.json" % asset_id))
                         .read_text(encoding="utf-8"))
    d = run_dir / "conditioning_dense" / asset_id / "orig"
    train_imgs = []
    for cam in payload["cameras"]:
        name = "cam%03d" % cam["camera_index"]
        img = np.asarray(Image.open(d / "rgb" / (name + ".png")), dtype=np.float32) / 255.0
        mask = np.asarray(Image.open(d / "mask" / (name + ".png"))) > 127
        train_imgs.append(img[..., :3] * mask[..., None])
    _, train_cams = gs.load_camera_inputs(run_dir, asset_id, "traindense")

    torch.manual_seed(0)
    pts, colors = gs.init_points_from_depth(run_dir, asset_id, MAX_POINTS)
    n = int(pts.shape[0])
    diag = 0.2
    params = [
        pts.clone().requires_grad_(True),
        torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).repeat(n, 1).requires_grad_(True),
        torch.log(torch.full((n, 3), diag / (n ** 0.5) * 2.0, device=dev)).requires_grad_(True),
        torch.logit(torch.full((n,), 0.7, device=dev)).requires_grad_(True),
        colors.clone().requires_grad_(True),
    ]
    opt = torch.optim.Adam([
        {"params": params[0], "lr": 1.6e-4 * diag}, {"params": params[1], "lr": 1e-3},
        {"params": params[2], "lr": 5e-3}, {"params": params[3], "lr": 5e-2},
        {"params": params[4], "lr": 2.5e-3}])
    gt = [torch.tensor(i, device=dev) for i in train_imgs]
    t0 = time.time()
    for it in range(iters):
        k = it % len(gt)
        loss = torch.nn.functional.l1_loss(gs.render_gsplat(params, [train_cams[k]])[0], gt[k])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    train_s = time.time() - t0

    _, test_cams = gs.load_camera_inputs(run_dir, asset_id, "test")
    test_imgs, test_masks = gs.load_images(run_dir, asset_id, "test", "orig")
    with torch.no_grad():
        rends = gs.render_gsplat(params, test_cams)
    ps, ss, fl = [], [], []
    for r, g, m in zip(rends, test_imgs, test_masks):
        rn = r.cpu().numpy()
        ps.append(gs.psnr(rn, g))
        ss.append(structural_similarity(g, rn, channel_axis=2, data_range=1.0))
        lit = rn.max(axis=2) > 0.02
        fl.append(float((lit & ~m).sum()) / max(float(lit.sum()), 1.0))

    means, quats, log_scales, op_logits, rgbs = [p.detach() for p in params]
    quats = quats / quats.norm(dim=1, keepdim=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz,
             means=means.cpu().numpy().astype(np.float32),
             quats=quats.cpu().numpy().astype(np.float32),
             scales=torch.exp(log_scales).cpu().numpy().astype(np.float32),
             opac=torch.sigmoid(op_logits).cpu().numpy().astype(np.float32),
             rgb=rgbs.clamp(0, 1).cpu().numpy().astype(np.float32))
    return {"npz": str(out_npz), "points": n, "train_views": len(train_imgs),
            "iters": iters, "train_s": round(train_s, 1),
            "psnr_mean": float(np.mean(ps)), "psnr_min": float(np.min(ps)),
            "ssim_mean": float(np.mean(ss)),
            "floater_frac_mean": float(np.mean(fl)), "floater_frac_max": float(np.max(fl))}


def stage_appearance(run_dir: Path, inventory_path: Path, ids, force: bool,
                     iters: int, dense_views: int) -> int:
    import stage1a_camera_plan as camplan
    import stage1a_conditioning as cond

    inventory = {e["id"]: e for e in
                 json.loads(inventory_path.read_text(encoding="utf-8"))["assets"]}
    depth_convention = cond.measure_mujoco_depth_convention()
    print("[appearance] MuJoCo depth convention: %s" % depth_convention, flush=True)

    def one(aid):
        require_stage(run_dir, "import", aid)
        prov = run_dir / "canonical_asset" / aid / "provenance.json"
        argv = sys.argv
        sys.argv = ["stage1a_camera_plan.py", "--provenance", str(prov),
                    "--out-dir", str(run_dir)]
        try:
            if camplan.main() != 0:
                raise RuntimeError("stage1a_camera_plan failed")
        finally:
            sys.argv = argv
        dense_plan(run_dir, aid, dense_views)

        sys.argv = ["stage1a_conditioning.py", "--run-dir", str(run_dir), "--assets", aid]
        try:
            if cond.main() != 0:
                raise RuntimeError("stage1a_conditioning failed")
        finally:
            sys.argv = argv
        # `conditioning_manifest.json` is written whole by each invocation, so
        # per-asset calls leave only the last asset's.  Keep a copy beside the
        # asset's own renders; otherwise the record of what was rendered exists
        # for one asset out of fourteen.
        shared = run_dir / "conditioning_manifest.json"
        if shared.is_file():
            (run_dir / "conditioning" / aid / "manifest.json").write_text(
                shared.read_text(encoding="utf-8"), encoding="utf-8")
        dense_render(run_dir, aid, inventory, depth_convention)

        fit = fit_and_save(run_dir, aid, run_dir / "appearance" / aid / "gs_dense.npz", iters)
        (run_dir / "appearance" / aid / "fit_report.json").write_text(
            json.dumps(fit, indent=2), encoding="utf-8")
        print("  %s: %d views, %.3f dB (min %.3f), floater max %.5f, %d pts, %.1f s"
              % (aid, fit["train_views"], fit["psnr_mean"], fit["psnr_min"],
                 fit["floater_frac_max"], fit["points"], fit["train_s"]), flush=True)
        return fit

    return run_over_assets(run_dir, "appearance", ids, one, force)


# --------------------------------------------------------------------------- #
# S4 package
# --------------------------------------------------------------------------- #
def stage_package(run_dir: Path, inventory_path: Path, ids, force: bool,
                  out_root: Path) -> int:
    import numpy as np
    import mujoco
    from asset_package import build_package, load_package, write_package
    from appearance_gsplat_artifact import COLOR_DIRECT_RGB, write_gsplat_npz_v2

    inventory = {e["id"]: e for e in
                 json.loads(inventory_path.read_text(encoding="utf-8"))["assets"]}
    import_rows = load_stage(run_dir, "import")

    mjcf_template = """<mujoco model="{aid}_package">
  <compiler angle="radian" meshdir=""/>
  <asset>
    <mesh name="{aid}_visual" file="{visual}"/>
{hull_assets}
  </asset>
  <worldbody>
    <body name="{aid}" pos="0 0 0">
      <freejoint name="{aid}_free"/>
      <!-- mass is what a LIBERO task scene simulates for this asset, not the
           standalone compile of its MJCF: that counts the visual mesh's own
           density and comes out {ratio:.2f}x heavier here.  Inertia is the
           repaired watertight solid's, rescaled to that mass. -->
      <inertial pos="{cx} {cy} {cz}" mass="{mass}" fullinertia="{f0} {f1} {f2} {f3} {f4} {f5}"/>
      <geom name="{aid}_visual" type="mesh" mesh="{aid}_visual" group="2"
            contype="0" conaffinity="0" density="0"/>
{hull_geoms}
    </body>
  </worldbody>
</mujoco>
"""

    def one(aid):
        imp = require_stage(run_dir, "import", aid)
        phys_row = require_stage(run_dir, "physics", aid)
        app_row = require_stage(run_dir, "appearance", aid)
        phys = json.loads(Path(phys_row["report"]).read_text(encoding="utf-8"))
        inertial = phys["inertial"]
        hulls = [Path(h) for h in phys_row["hulls"]]
        pkg_dir = out_root / aid
        if pkg_dir.exists():
            import shutil
            shutil.rmtree(pkg_dir)
        pkg_dir.mkdir(parents=True)

        mjcf = pkg_dir / ("%s.xml" % aid)
        mjcf.write_text(mjcf_template.format(
            aid=aid, visual=phys_row["solid"],
            hull_assets="\n".join('    <mesh name="%s_hull%d" file="%s"/>' % (aid, i, h)
                                  for i, h in enumerate(hulls)),
            hull_geoms="\n".join(
                '      <geom name="%s_hull%d" type="mesh" mesh="%s_hull%d" group="3"/>'
                % (aid, i, aid, i) for i in range(len(hulls))),
            ratio=inertial["mass_standalone_kg"] / max(inertial["mass_kg"], 1e-12),
            cx=inertial["com_m"][0], cy=inertial["com_m"][1], cz=inertial["com_m"][2],
            mass=inertial["mass_kg"], f0=inertial["inertia_full"][0],
            f1=inertial["inertia_full"][1], f2=inertial["inertia_full"][2],
            f3=inertial["inertia_full"][3], f4=inertial["inertia_full"][4],
            f5=inertial["inertia_full"][5]), encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(mjcf))
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, aid)
        compiled_mass = float(model.body_mass[bid])
        if abs(compiled_mass - inertial["mass_kg"]) > 1e-9:
            raise RuntimeError("package MJCF compiles to %.9f kg, expected %.9f"
                               % (compiled_mass, inertial["mass_kg"]))

        dense = dict(np.load(app_row["npz"]))
        art = pkg_dir / ("%s_gs_dense%d.npz" % (aid, app_row["train_views"]))
        art_sha = write_gsplat_npz_v2(
            art, color_encoding=COLOR_DIRECT_RGB,
            means_splat_m=dense["means"].astype(np.float32),
            quats_wxyz=dense["quats"].astype(np.float32),
            scales_m=dense["scales"].astype(np.float32),
            opacities=dense["opac"].astype(np.float32),
            sh_coefficients=dense["rgb"].astype(np.float32)[:, None, :])

        qa = pkg_dir / ("%s_qa.json" % aid)
        qa.write_text(json.dumps({
            "appearance_fit": {k: app_row[k] for k in
                               ("train_views", "iters", "points", "psnr_mean", "psnr_min",
                                "ssim_mean", "floater_frac_mean", "floater_frac_max")},
            "geometry_gate": {"status": "NOT_SCORED",
                              "note": "gate v4 thresholds were calibrated on A01/A04/A07 "
                                      "only (audit F06); scoring this population is a "
                                      "separate step"},
            "physics": {"repaired": phys["repaired"], "coacd": phys["coacd"],
                        "extents_mm": phys["extents_mm"]},
            "mass": {"simulated_kg": inertial["mass_kg"],
                     "standalone_kg": inertial["mass_standalone_kg"],
                     "source": inertial["mass_source"],
                     "compiled_from_package_mjcf_kg": compiled_mass},
            "identity": {"canonical_geometry_hash": imp["canonical_geometry_hash"],
                         "inventory_bridge_ok": imp["identity_bridge"]},
        }, indent=2), encoding="utf-8")

        manifest = build_package(
            asset_id=aid, canonical_mesh=phys_row["solid"], mjcf=mjcf,
            collision_hulls=hulls,
            properties={
                "mass_kg": inertial["mass_kg"],
                "source": inertial["mass_source"],
                "inertia_source": inertial["inertia_source"],
                "inertia_diag_kg_m2": inertial["inertia_diag_kg_m2"],
                "inertia_full_object_frame": inertial["inertia_full"],
                "canonical_volume_m3": phys["repaired"]["volume_cm3"] * 1e-6,
                "standalone_mass_kg": inertial["mass_standalone_kg"],
            },
            appearance_artifact=art, color_encoding=COLOR_DIRECT_RGB,
            # The fit is made from renders of the canonical mesh in its own body
            # frame, so object and splat frames coincide.  Stated, not assumed.
            T_object_splat=np.eye(4).tolist(), qa_report=qa, root=pkg_dir,
            extra={
                "canonical_geometry_hash": imp["canonical_geometry_hash"],
                "candidate_id": inventory[aid]["candidate_id"],
                "source_family": inventory[aid]["source_family"],
                "coacd_directory": Path(phys_row["hulls"][0]).parent.name,
                "appearance_release_status": "candidate",
                "appearance_release_reason":
                    "%d-view fit @%d on this asset's own renders (%.3f dB); geometry "
                    "gate not scored for this population"
                    % (app_row["train_views"], app_row["iters"], app_row["psnr_mean"]),
                "appearance_artifact_sha256": art_sha,
                "batch": "W6 stable_hope_objects family, batch_asset_pipeline.py",
                "run_dir": str(run_dir),
            })
        write_package(pkg_dir / "package.json", manifest)
        back = load_package(pkg_dir / "package.json", expected_asset_id=aid)
        art_mb = art.stat().st_size / 2 ** 20
        return {"package": str(pkg_dir / "package.json"), "hulls": len(hulls),
                "mass_kg": inertial["mass_kg"], "artifact_mb": round(art_mb, 2),
                "psnr_mean": app_row["psnr_mean"], "verified": back["asset_id"] == aid}

    return run_over_assets(run_dir, "package", ids, one, force)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=STAGES + ("status",))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--assets", default="",
                    help="comma-separated ids; default is every id in the inventory")
    ap.add_argument("--packages-out", default=None,
                    help="package root for --stage package (default <run-dir>/packages)")
    ap.add_argument("--iters", type=int, default=FIT_ITERS)
    ap.add_argument("--dense-views", type=int, default=DENSE_VIEWS)
    ap.add_argument("--force", action="store_true",
                    help="redo assets already marked ok in this stage")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = Path(args.inventory)
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    ids = ([a.strip() for a in args.assets.split(",") if a.strip()]
           or [e["id"] for e in inventory["assets"]])

    if args.stage == "status":
        print("run-dir: %s\ninventory: %s (%d assets)\npipeline: %s\n"
              % (run_dir, inventory_path, len(inventory["assets"]), PIPELINE_ROOT))
        print("%-6s %s" % ("asset", "  ".join("%-12s" % s for s in STAGES)))
        rows = {s: load_stage(run_dir, s) for s in STAGES}
        for aid in ids:
            cells = []
            for s in STAGES:
                r = rows[s].get(aid)
                cells.append("-" if r is None else ("ok" if r.get("ok") else "FAILED"))
            print("%-6s %s" % (aid, "  ".join("%-12s" % c for c in cells)))
        for s in STAGES:
            ok = sum(1 for r in rows[s].values() if r.get("ok"))
            print("%-12s %d ok / %d recorded" % (s, ok, len(rows[s])))
        return 0

    print("[batch] stage=%s assets=%d run-dir=%s" % (args.stage, len(ids), run_dir), flush=True)
    if args.stage == "import":
        return stage_import(run_dir, inventory_path, ids, args.force)
    if args.stage == "physics":
        return stage_physics(run_dir, inventory_path, ids, args.force)
    if args.stage == "appearance":
        return stage_appearance(run_dir, inventory_path, ids, args.force,
                                args.iters, args.dense_views)
    if args.stage == "package":
        out = Path(args.packages_out) if args.packages_out else run_dir / "packages"
        return stage_package(run_dir, inventory_path, ids, args.force, out)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
