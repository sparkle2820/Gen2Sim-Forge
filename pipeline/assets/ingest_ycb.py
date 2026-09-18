#!/usr/bin/env python3
"""Ingest YCB google_16k meshes into the MJCF asset library, gated.

## Why YCB first, when docs/14 ranks PartNet-Mobility first

`docs/14`'s decision axes are ① coverage increment ② geometry lineage ③ format
reachability. On ① and ② PartNet-Mobility wins outright -- articulated objects
are our largest gap (7 -> 2346) and PN-M is the ROOT of that geometry. It is the
correct first pick and this file is not it.

It is not it because of ③, measured 2026-08-19 rather than assumed:

    sapien.ucsd.edu            connection times out from this network
    hf sapien-sim/PartNetMobility   gated: "manual" -- needs human approval
    ycb-benchmarks.s3...       HTTP 200, no auth, 2.8 MB/s from the run host

`docs/14` treats ③ as "can it reach MJCF", which is a property of the format.
Acquisition is a separate thing and it is the binding constraint here: PN-M is
unreachable today, so a source ranked below it that IS reachable is the correct
first ingest. YCB is docs/14's #4 and the highest-ranked REACHABLE entry among
the seven the task names.

📌 What this ordering is NOT: a licence argument. `docs/13` calls YCB the one
clean CC BY 4.0 asset licence of the seven and that is true, but `docs/14` §6 is
explicit that licence does not participate in "收不收". It is recorded in the
registry and it is why YCB's derived geometry could be redistributed -- it is
not why YCB was picked.

## What this produces

Per object: CoACD parts, an MJCF in the LIBERO/robosuite object convention, all
eight gates, and a registry entry keyed by `geometry_hash`.

⚠ Upstream meshes are never copied into the repo. `docs/13` and the task both
require that: local use and redistribution are different things, and the MJCF
references the upstream mesh by content hash plus a path outside the tree.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _modpath import setup as _modpath_setup; _modpath_setup()

import asset_gates as AG
import asset_registry as AR
from ingest_contracts import (
    CollisionProvenance, GateResult, IngestedAsset, LiberoInterfaceBinding,
    PhysicsProvenance, RenderAvailability, SourceIngestManifest, SourceRef,
    REQUIRED_CPU_GATES, UnitsFrame, assert_ingested, frozen_gate_threshold,
    passed_gate_set, sha256_file,
)

# ---------------------------------------------------------------------------
# YCB facts, each one checked rather than assumed
# ---------------------------------------------------------------------------

# The `google_16k` variant is a Google-scanner reconstruction decimated to ~16k
# faces, exported as OBJ in METRES with Z up. Both are verified per object by
# the scale and frame gates rather than trusted from this comment.
YCB_UNITS = UnitsFrame(
    source_length_unit="m", source_up_axis="z", source_handedness="right",
    scale_to_meters=1.0, axis_permutation=(0, 1, 2), axis_sign=(1.0, 1.0, 1.0),
    origin_convention="mesh_origin")

YCB_LICENSE = "CC-BY-4.0"
YCB_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/"

# LIBERO's own contact and material convention, measured 2026-08-19 over all 637
# friction-carrying geoms in `LIBERO/libero/libero/assets`. Matching it is what
# makes the ingested asset interchangeable with the baseline; deviating from it
# silently is what makes an asset that behaves differently for reasons nobody
# can find later.
LIBERO_SOLIMP = "0.998 0.998 0.001"
LIBERO_SOLREF = "0.001 1"
LIBERO_FRICTION = "0.95 0.3 0.1"
LIBERO_DENSITY = 100.0

# CoACD parameters. Not defaults.
#
# ⚠ `--max-convex-hull` was 20 until 2026-08-20 and that was a PROPAGATION BUG,
# not a choice. On 2026-08-20 the gate's `max_part_count` was corrected from 20
# to 42 so it would stop contradicting `max_normalized_hausdorff` (which comes
# from docs/06 §3's UNCAPPED sweep, whose knees run 9-42 parts). The producer
# was left at 20. Fixing a gate and not propagating the same correction to the
# thing that feeds it is how an asset gets refused for a budget it was never
# allowed to spend: measured on the first 8 GSO assets, **5 stopped at exactly
# 20 parts**, i.e. they hit the producer's ceiling rather than converging.
#
# The two numbers now come from the same place. The remaining mismatch is that
# `--threshold`/`--mcts-*` still follow docs/03 §2's capped sweep while the
# fidelity threshold follows docs/06 §3's uncapped one; that is recorded in the
# report's 存疑 list rather than silently reconciled.
COACD_ARGS = ["--threshold", "0.05", "--max-convex-hull", "42",
              "--mcts-max-depth", "5", "--mcts-nodes", "40",
              "--mcts-iterations", "250", "--pca", "--seed", "0",
              "--repair-numerical-convexity"]

COACD_THRESHOLD_LADDER = (0.05, 0.03, 0.02)

# Producer profiles. `standard` reproduces the calibrated ladder exactly; the
# other two exist to MEASURE what the current 42-hull cap costs these shapes.
# Nothing here changes a gate: the coacd gate still adjudicates every rung.
COACD_PROFILES = {
    "standard": {"ladder": (0.05, 0.03, 0.02), "max_convex_hull": 42,
                 "real_metric": False},
    "thin_wall": {"ladder": (0.05, 0.01), "max_convex_hull": 150,
                  "real_metric": False},
    # Fallback: the complex-rigid thresholds are in METRES, because that is the
    # unit the YCB meshes are in: --real-metric takes its threshold in the
    # mesh's own units, not millimetres. H1a-2 wrote 20/10/5 (i.e. twenty
    # METRES) and every complex-rigid asset came back as a single hull, so that
    # data is void; 0.02/0.01/0.005 is the same intent expressed in metres.
    "complex_rigid": {"ladder": (0.02, 0.01, 0.005), "max_convex_hull": 80,
                      "real_metric": True},
}


class AssetRejected(Exception):
    """A fail-closed refusal with a stable reason code (not a pipeline crash)."""

    def __init__(self, reason_code: str, detail: str):
        super().__init__(f"{reason_code}: {detail}")
        self.reason_code = reason_code
        self.detail = detail


def coacd_repair_refused(threshold: float, exc: RuntimeError,
                         profile: str = "standard") -> dict:
    """Turn a refused convexity repair into an attempt, not an exception.

    `coacd_asset_pipeline` refuses to publish a part whose convex repair is out
    of tolerance.  That is a producer verdict about THIS asset, so it must not
    abort the batch: the ladder records it and `ingest_one` turns it into a
    structured rejection.
    """
    message = str(exc)
    marker = "numerical convexity repair exceeds limits:"
    payload = message.split(marker, 1)[-1].strip() if marker in message else message
    try:
        parsed = json.loads(payload)
        detail = json.dumps({"reason_code": "COACD_REPAIR_REFUSED",
                             "violations": parsed.get("violations"),
                             "measured": {k: v for k, v in parsed.items()
                                          if k != "violations"}},
                            ensure_ascii=False)
    except json.JSONDecodeError:
        detail = f"COACD_REPAIR_REFUSED: {payload}"
    return {
        "threshold": threshold, "status": "REPAIR_REFUSED", "gate": None,
        "coacd_root": None, "part_count": 0, "parts": [], "rec": None,
        "solid": None, "haus": None, "nh": None, "nh_old": None,
        "normalized_hausdorff": None, "under": None, "over": None,
        "params_sha": hashlib.sha256(
            json.dumps(coacd_args_for(threshold, profile), sort_keys=True).encode()
        ).hexdigest(),
        "detail": detail, "profile": profile,
    }


def coacd_args_for(threshold: float, profile: str = "standard") -> list[str]:
    """COACD_ARGS with the profile's `--threshold` and `--max-convex-hull`.

    Only those two values are ever replaced, and `--real-metric` is appended
    only for a profile that declares it. `coacd_args_for(t)` is unchanged for
    every existing caller.
    """
    spec = COACD_PROFILES[profile]
    out = list(COACD_ARGS)
    for i in range(len(out) - 1):
        if out[i] == "--threshold":
            out[i + 1] = f"{threshold:g}"
            break
    else:
        raise ValueError("COACD_ARGS missing --threshold")
    for i in range(len(out) - 1):
        if out[i] == "--max-convex-hull":
            out[i + 1] = str(spec["max_convex_hull"])
            break
    if spec["real_metric"] and "--real-metric" not in out:
        out.append("--real-metric")
    return out


def run_coacd_ladder(thresholds, attempt_fn):
    """Try declared producer thresholds until PASS or NOT_ADJUDICABLE.

    ``REPAIR_REFUSED`` behaves like ``FAIL`` for the purpose of trying the next
    rung -- a smaller threshold sometimes gets past the convexity repair -- but
    when no rung succeeds a real ``FAIL`` outranks it, so the published verdict
    stays the measurable one whenever one exists.
    """
    attempts = []
    chosen = None
    for threshold in thresholds:
        attempt = attempt_fn(threshold)
        attempts.append(attempt)
        if attempt["status"] in ("PASS", "NOT_ADJUDICABLE"):
            chosen = attempt
            break
    if chosen is None:
        fails = [a for a in attempts if a["status"] == "FAIL"]
        chosen = fails[-1] if fails else attempts[-1]
    return chosen, attempts


MJCF_TEMPLATE = """<mujoco model="{name}">
  <compiler angle="radian" meshdir="{meshdir}" texturedir="{meshdir}"/>
  <asset>
{textures}
    <mesh name="{name}_vis" file="{visual_rel}"/>
{col_meshes}
  </asset>
  <worldbody>
    <body name="{name}">
      <freejoint name="{name}_joint"/>
      <geom name="{name}_vis" type="mesh" mesh="{name}_vis" group="1"
            contype="0" conaffinity="0" density="0"
            solimp="{solimp}" solref="{solref}" friction="{friction}"{material}/>
{col_geoms}
      <site name="bottom_site" pos="0 0 {zmin:.6f}" size="0.002" rgba="1 0 0 0"/>
      <site name="top_site" pos="0 0 {zmax:.6f}" size="0.002" rgba="0 1 0 0"/>
      <site name="horizontal_radius_site" pos="{hr:.6f} 0 0" size="0.002" rgba="0 0 1 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def extract(tgz: Path, dest: Path) -> Path:
    """Extract one YCB archive and return the textured OBJ."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(dest)
    hits = sorted(glob.glob(str(dest / "**" / "textured.obj"), recursive=True))
    if len(hits) != 1:
        raise ValueError(f"{tgz.name}: expected one textured.obj, found {len(hits)}")
    return Path(hits[0])


def mesh_facts(obj_path: Path) -> dict:
    import trimesh
    m = trimesh.load(obj_path, force="mesh", process=False)
    uv = getattr(m.visual, "uv", None)
    hull = m.convex_hull
    # Volume for the density gate must NOT be the sum of the collision parts:
    # the parts are what MuJoCo integrated the mass from, so that ratio is
    # exactly the declared density by construction and the gate would be a
    # tautology. The visual solid's own volume is an independent quantity.
    vol = float(abs(m.volume)) if m.is_watertight else float(abs(hull.volume))
    return {
        "n_vertices": int(len(m.vertices)), "n_faces": int(len(m.faces)),
        "extents": np.asarray(m.extents, float),
        "bounds": np.asarray(m.bounds, float),
        "watertight": bool(m.is_watertight),
        "volume_m3": vol,
        "volume_source": "mesh" if m.is_watertight else "convex_hull",
        "signed_volume": float(m.volume),
        "has_uv": bool(uv is not None and len(uv) > 0),
    }


def build_mjcf(name, out_dir: Path, visual_obj: Path, part_paths, facts,
               texture: Path | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meshdir = os.path.relpath(visual_obj.parent, out_dir)
    tex_block = mat = ""
    if texture is not None:
        rel = os.path.relpath(texture, visual_obj.parent)
        tex_block = (f'    <texture type="2d" name="{name}_tex" file="{rel}"/>\n'
                     f'    <material name="{name}_mat" texture="{name}_tex" '
                     f'specular="0.3" shininess="0.3"/>')
        mat = f' material="{name}_mat"'
    col_meshes, col_geoms = [], []
    for i, p in enumerate(part_paths):
        rel = os.path.relpath(p, visual_obj.parent)
        col_meshes.append(f'    <mesh name="{name}_col{i:03d}" file="{rel}"/>')
        col_geoms.append(
            f'      <geom name="{name}_col{i:03d}" type="mesh" mesh="{name}_col{i:03d}"\n'
            f'            group="0" contype="1" conaffinity="1" condim="3"\n'
            f'            density="{LIBERO_DENSITY}" friction="{LIBERO_FRICTION}"\n'
            f'            solimp="{LIBERO_SOLIMP}" solref="{LIBERO_SOLREF}"\n'
            f'            rgba="0.8 0.8 0.8 0.3"/>')
    lo, hi = facts["bounds"]
    xml = MJCF_TEMPLATE.format(
        name=name, meshdir=meshdir, textures=tex_block,
        visual_rel=visual_obj.name, col_meshes="\n".join(col_meshes),
        col_geoms="\n".join(col_geoms), material=mat,
        solimp=LIBERO_SOLIMP, solref=LIBERO_SOLREF, friction=LIBERO_FRICTION,
        zmin=float(lo[2]), zmax=float(hi[2]),
        hr=float(max(abs(hi[0]), abs(lo[0]), abs(hi[1]), abs(lo[1]))))
    p = out_dir / f"{name}.xml"
    p.write_text(xml)
    return p


def world_wrap(mjcf: Path, out: Path, z0=0.20, theta=0.0, gravity=True,
               translation_only=False) -> Path:
    """Object + floor + robosuite runtime options, for the dynamic gates.

    ⚠ `translation_only` replaces the free joint with three slide joints for the
    friction probe, and it is not a convenience. Measured 2026-08-19 on YCB's
    master chef can: on a 38.5 deg incline -- comfortably below atan(0.95) --
    the can travelled 25.7 m. It was not sliding, it was ROLLING, which a
    cylinder does at any friction. The incline probe silently answers a
    different question for every rollable shape, so the rotational degrees of
    freedom are removed and the probe measures the sliding coefficient alone.
    """
    import math
    g = 9.81 if gravity else 0.0
    body = mjcf.stem
    rel = os.path.relpath(mjcf, out.parent)
    out.write_text(f"""<mujoco>
  <option timestep="0.002" impratio="20" cone="elliptic"
          gravity="{g * math.sin(theta):.9f} 0 {-g * math.cos(theta):.9f}"/>
  <worldbody>
    <geom name="_floor" type="plane" size="2 2 0.1" contype="1" conaffinity="1"
          solimp="{LIBERO_SOLIMP}" solref="{LIBERO_SOLREF}" friction="{LIBERO_FRICTION}"/>
    <light pos="0 0 2" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <camera name="probe" pos="0.45 -0.45 0.35" xyaxes="0.7 0.7 0 -0.35 0.35 0.87"/>
  </worldbody>
  <include file="{rel}"/>
</mujoco>
""")
    if translation_only:
        pass
    # ⚠ ALWAYS rewrite the pos. An earlier version only set it when absent, so
    # the incline probe silently reused the 0.20 m drop height from the settle
    # world -- and then measured a 30 m ballistic trajectory as "sliding".
    import re as _re
    txt = mjcf.read_text()
    txt = _re.sub(rf'<body name="{body}"[^>]*>',
                  f'<body name="{body}" pos="0 0 {z0:.6f}">', txt, count=1)
    if translation_only:
        txt = _re.sub(r'<freejoint[^>]*/>',
                      f'<joint name="{body}_sx" type="slide" axis="1 0 0"/>\n'
                      f'      <joint name="{body}_sy" type="slide" axis="0 1 0"/>\n'
                      f'      <joint name="{body}_sz" type="slide" axis="0 0 1"/>',
                      txt, count=1)
    else:
        txt = _re.sub(r'<joint name="[^"]*_sx"[^>]*/>\s*<joint name="[^"]*_sy"[^>]*/>'
                      r'\s*<joint name="[^"]*_sz"[^>]*/>',
                      f'<freejoint name="{body}_joint"/>', txt, count=1)
    mjcf.write_text(txt)
    return out


def compiled_mesh_verts(model, mesh_name: str) -> np.ndarray:
    import mujoco
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    a = int(model.mesh_vertadr[mid]); n = int(model.mesh_vertnum[mid])
    return np.asarray(model.mesh_vert[a:a + n], dtype=float)


def compiled_mesh_extents(model, mesh_name: str) -> np.ndarray:
    import mujoco
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    if mid < 0:
        raise ValueError(f"no compiled mesh {mesh_name!r}")
    a = int(model.mesh_vertadr[mid]); n = int(model.mesh_vertnum[mid])
    v = np.asarray(model.mesh_vert[a:a + n], dtype=float)
    return v.max(axis=0) - v.min(axis=0)




def route_after_ladder(auto_route, profile, chosen, attempts, thickness_ratio):
    """Should this standard-ladder result be re-run in another channel?

    Pure: no I/O, no CoACD. The trigger is the RESULT (the 42-hull cap or a
    fully exhausted ladder), never a prediction from descriptors -- H1a-3
    measured that the best descriptor covered only 12 of 19.
    """
    routing = {"triggered": False, "reason": None, "thickness_ratio": None,
               "routed_to": None, "standard_profile": profile,
               "standard_part_count": chosen["part_count"] if chosen else None,
               "standard_status": chosen["status"] if chosen else None}
    if not auto_route or profile != "standard":
        return routing
    hit_cap = bool(chosen) and chosen["part_count"] == COACD_PROFILES["standard"]["max_convex_hull"]
    exhausted = bool(attempts) and all(a["status"] == "FAIL" for a in attempts)
    if not (hit_cap or exhausted):
        return routing
    target = ("thin_wall" if (thickness_ratio is not None and thickness_ratio < 0.02)
              else "complex_rigid")
    routing.update({"triggered": True,
                    "reason": "part_cap_hit" if hit_cap else "ladder_exhausted",
                    "thickness_ratio": thickness_ratio, "routed_to": target})
    return routing


def _thickness_ratio(extracted_dir, obj_path):
    """Median wall thickness / bbox diagonal of the visual mesh, or None.

    Computed only for the assets that actually route, so the standard path pays
    nothing for this. `thin_wall_metrics` lives with the H1c-1 results.
    """
    try:
        import trimesh
        script = (Path(HERE).resolve().parents[1] / "results" / "horizontal"
                  / "h1c1-20260916T130518Z-28d5e5a-thin-wall-metrics")
        if str(script) not in sys.path:
            sys.path.insert(0, str(script))
        import thin_wall_metrics as TWM
        mesh = trimesh.load(str(obj_path), force="mesh", process=True)
        pts, fidx = trimesh.sample.sample_surface(mesh, 2000, seed=0)
        normals = np.asarray(mesh.face_normals, dtype=float)[fidx]
        thickness, _ = TWM.local_thickness(mesh, pts, normals)
        finite = thickness[np.isfinite(thickness)]
        diag = float(np.linalg.norm(mesh.extents))
        if not len(finite) or diag <= 0:
            return None
        return float(np.median(finite) / diag)
    except Exception:
        return None


def coacd_cache_dir(work: Path, ycb_id: str, threshold: float,
                    profile: str = "standard") -> Path:
    """Where a rung's decomposition is cached.

    The threshold alone is NOT a unique key: `standard` at 0.05 (cap 42) and
    `thin_wall` at 0.05 (cap 150) are different decompositions of the same
    asset, and a bare `t0.05` lets whichever ran first satisfy the other.
    `standard` keeps the historical path so existing caches stay valid.
    """
    suffix = "" if profile == "standard" else f"-{profile}"
    return work / "coacd" / ycb_id / f"t{threshold:g}{suffix}"


def _run_one_coacd(threshold: float, obj: Path, work: Path, ycb_id: str,
                   profile: str = "standard") -> dict:
    import coacd_solid_metrics as CSM
    from coacd_surface_metrics import measure_surface_hausdorff

    root = coacd_cache_dir(work, ycb_id, threshold, profile)
    if not (root / "index.json").is_file():
        if root.exists():
            # A directory left behind by an interrupted run carries no index.json;
            # reusing it would publish a partial decomposition as a finished one.
            shutil.rmtree(root)
        try:
            _run([sys.executable, os.path.join(HERE, "coacd_asset_pipeline.py"),
                  "--input", str(obj), "--output-root", str(root)]
                 + coacd_args_for(threshold, profile))
        except RuntimeError as exc:
            if "numerical convexity repair exceeds limits" in str(exc):
                return coacd_repair_refused(threshold, exc, profile)
            raise
    index = json.loads((root / "index.json").read_text())
    rec = index["assets"][0]
    parts = sorted((root / "assets" / rec["asset"]).glob("part_*.obj"))
    params_sha = hashlib.sha256(
        json.dumps(rec["parameters"], sort_keys=True).encode()).hexdigest()
    haus = measure_surface_hausdorff(obj, root, scale=(1.0, 1.0, 1.0))
    nh_old = float(haus["sampled_symmetric_hausdorff_normalized"])
    solid, solid_err = None, None
    try:
        solid = CSM.measure_solid_coverage(obj, parts, surface_samples=8000,
                                           vertex_samples=4000, seed=0)
        nh = float(solid["symmetric_normalized"])
        gate = AG.check_coacd(
            nh, len(parts), all(p["convex"] for p in rec["parts"]),
            under_coverage=solid["under_coverage_normalized"],
            over_coverage=solid["over_coverage_normalized"],
            measurement="solid_over_under_coverage_v1")
        status = "PASS" if gate.passed else "FAIL"
        detail = gate.detail
        under = float(solid["under_coverage_normalized"])
        over = float(solid["over_coverage_normalized"])
    except ValueError as exc:
        solid_err = str(exc)
        nh = float("nan")
        gate = GateResult(gate="coacd", passed=False,
                          measured={"measurement": "REFUSED", "part_count": len(parts),
                                    "old_surface_hausdorff": nh_old},
                          threshold=frozen_gate_threshold(
                              {"containment_floor": CSM.MIN_CONTAINMENT_AGREEMENT}),
                          detail=("fidelity could not be measured: " + solid_err +
                                  " -- this is 'not adjudicable', NOT 'the asset is bad'"))
        status = "NOT_ADJUDICABLE"
        detail = gate.detail
        under = over = None
    return {
        "threshold": threshold, "status": status, "gate": gate, "profile": profile,
        "coacd_root": root, "part_count": len(parts), "params_sha": params_sha,
        "normalized_hausdorff": nh_old, "under": under, "over": over,
        "detail": detail, "parts": parts, "rec": rec, "solid": solid,
        "nh": nh, "haus": haus,
    }

def ingest_one(tgz: Path, work: Path, registry: AR.AssetRegistry,
               identity_ledger: AR.IdentityLedger,
               archive_sha: str, coacd_profile: str = "standard",
               auto_route: bool = False) -> IngestedAsset:
    import mujoco
    import trimesh
    sys.path.insert(0, os.path.dirname(HERE))
    from _modpath import setup as _modpath_setup; _modpath_setup()
    from coacd_surface_metrics import measure_surface_hausdorff

    ycb_id = tgz.name.replace("_google_16k.tgz", "")
    name = f"ycb_{ycb_id}"
    print(f"\n=== {name} ===", flush=True)

    try:
        obj = extract(tgz, work / "extracted" / ycb_id)
    except ValueError as exc:
        if "expected one textured.obj" in str(exc):
            raise AssetRejected("SOURCE_DEFECT", str(exc))
        raise
    facts = mesh_facts(obj)
    tex = obj.parent / "texture_map.png"
    tex = tex if tex.is_file() else None
    print(f"  mesh: {facts['n_vertices']} verts / {facts['n_faces']} faces  "
          f"watertight={facts['watertight']}  uv={facts['has_uv']}  "
          f"extents={np.round(facts['extents'], 4).tolist()}", flush=True)

    gh = AR.geometry_hash(str(obj))
    vis_sha = sha256_file(str(obj))

    # ---- CoACD ladder: retry with a smaller producer threshold on a
    # measurable FAIL, and stop immediately on NOT_ADJUDICABLE.
    chosen, ladder_attempts = run_coacd_ladder(
        COACD_PROFILES[coacd_profile]["ladder"],
        lambda t: _run_one_coacd(t, obj, work, ycb_id, coacd_profile))
    needs_route = (auto_route and coacd_profile == "standard"
                   and (chosen["part_count"] == COACD_PROFILES["standard"]["max_convex_hull"]
                        or all(a["status"] == "FAIL" for a in ladder_attempts)))
    ratio = _thickness_ratio(work / "extracted" / ycb_id, obj) if needs_route else None
    routing = route_after_ladder(auto_route, coacd_profile, chosen, ladder_attempts, ratio)
    if routing["triggered"]:
        target = routing["routed_to"]
        routed, routed_attempts = run_coacd_ladder(
            COACD_PROFILES[target]["ladder"],
            lambda t: _run_one_coacd(t, obj, work, ycb_id, target))
        ladder_attempts = ladder_attempts + routed_attempts
        chosen = routed
        routing["routed_part_count"] = routed["part_count"]
        routing["routed_status"] = routed["status"]
        print("  routing: %s -> %s (thickness_ratio=%s)"
              % (routing["reason"], target, ratio), flush=True)
    for attempt in ladder_attempts:
        sym = (f"{attempt['nh']:.5f}" if attempt['solid'] is not None else "REFUSED")
        print(f"  ladder t={attempt['threshold']:g} status={attempt['status']} "
              f"parts={attempt['part_count']} sym={sym}", flush=True)
    coacd_root = chosen["coacd_root"]
    parts = chosen["parts"]
    rec = chosen["rec"]
    params_sha = chosen["params_sha"]
    nh_old = chosen["normalized_hausdorff"]
    nh = chosen["nh"]
    solid = chosen["solid"]
    solid_err = None if solid is not None else chosen["detail"]
    haus = chosen["haus"]
    ladder_path = work / "coacd" / ycb_id / "ladder.json"
    ladder_path.parent.mkdir(parents=True, exist_ok=True)
    ladder_path.write_text(json.dumps({"routing": routing, "attempts": [
        {
            "threshold": a["threshold"],
            "status": a["status"],
            "part_count": a["part_count"],
            "params_sha": a["params_sha"],
            "normalized_hausdorff": a["normalized_hausdorff"],
            "under": a["under"],
            "over": a["over"],
            "detail": a["detail"],
            "profile": a.get("profile", coacd_profile),
        }
        for a in ladder_attempts
    ]}, ensure_ascii=False))
    if chosen["status"] == "REPAIR_REFUSED":
        # ladder.json above is the evidence; the asset itself is a rejection.
        raise AssetRejected("COACD_REPAIR_REFUSED", chosen["detail"])
    print(f"  coacd: {len(parts)} parts, OLD surface-Hausdorff {nh_old:.5f}; "
          f"SOLID " + (f"under {solid['under_coverage_normalized']:.5f} over "
                       f"{solid['over_coverage_normalized']:.5f} sym {nh:.5f}"
                       if solid else f"REFUSED ({solid_err[:60]})"), flush=True)
    print(f"  (old tool detail) normalized Hausdorff {nh_old:.5f} "
          f"({haus['sampled_symmetric_hausdorff_mm']:.2f} mm)  "
          f"[src->cand max {haus['source_to_candidate']['max'] * 1e3:.2f} mm p95 "
          f"{haus['source_to_candidate']['p95'] * 1e3:.2f} | cand->src max "
          f"{haus['candidate_to_source']['max'] * 1e3:.2f} mm p95 "
          f"{haus['candidate_to_source']['p95'] * 1e3:.2f}]", flush=True)

    # ---- MJCF + compile
    mjcf = build_mjcf(name, work / "mjcf" / ycb_id, obj, parts, facts, tex)
    world = world_wrap(mjcf, work / "mjcf" / ycb_id / f"{name}_world.xml",
                       z0=float(-facts["bounds"][0][2]) + 0.02)
    try:
        model = mujoco.MjModel.from_xml_path(str(world))
    except ValueError as exc:
        if "mesh volume is too small" in str(exc):
            raise AssetRejected("MJCF_DEGENERATE_PART", str(exc))
        raise
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    mass = float(model.body_mass[bid])
    inertia = [float(x) for x in model.body_inertia[bid]]
    gfric = None
    for g in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) == f"{name}_col000":
            gfric = tuple(float(x) for x in model.geom_friction[g])
    print(f"  compiled: mass {mass:.6g} kg  inertia {np.round(inertia, 8).tolist()}",
          flush=True)

    # ---- dynamics for the gates
    settle = AG.simulate_settle(model, name)
    offset = AG.measure_collision_visual_offset(model)
    mu = gfric[0]
    rest_z = float(-facts["bounds"][0][2]) + 1e-4      # bottom just above the floor
    def builder(theta):
        w = world_wrap(mjcf, work / "mjcf" / ycb_id / f"{name}_incl.xml",
                       z0=rest_z, theta=theta, translation_only=True)
        return mujoco.MjModel.from_xml_path(str(w)), name
    slide_lo, slide_hi = AG.measure_incline_slide(builder, mu)
    world_wrap(mjcf, work / "mjcf" / ycb_id / f"{name}_world.xml",
               z0=float(-facts["bounds"][0][2]) + 0.02)   # restore the freejoint
    print(f"  settle: {settle['contacts_seen']} contacts, resting pen "
          f"{settle['max_penetration'] * 1e3:.4f} mm, impact "
          f"{settle['impact_penetration'] * 1e3:.3f} mm, col/vis offset {offset:.4f}",
          flush=True)
    print(f"  incline: {slide_lo * 1e3:.4f} mm below / {slide_hi * 1e3:.1f} mm above "
          f"atan({mu})", flush=True)

    # ---- gates 1-7 (render is filled in by the render pass)
    gates = {}
    for key, fn in (
        ("watertight", lambda: AG.check_watertight([str(p) for p in parts], str(obj))),
        ("scale", lambda: AG.check_scale(facts["extents"])),
        ("frame", lambda: AG.check_frame(
            YCB_UNITS, facts["extents"], compiled_mesh_extents(model, f"{name}_vis"),
            source_signed_volume=facts["signed_volume"],
            source_circumradius=AG.invariant_scale(AR._load_vertices(str(obj))),
            compiled_circumradius=AG.invariant_scale(
                compiled_mesh_verts(model, f"{name}_vis")))),
        ("coacd", lambda: chosen["gate"]),
        ("collision", lambda: AG.check_collision(
            model, contacts_seen=settle["contacts_seen"],
            max_penetration=settle["max_penetration"],
            collision_visual_offset=offset)),
        ("mass", lambda: AG.check_mass(mass, mass, inertia, facts["volume_m3"])),
        ("friction", lambda: AG.check_friction(
            gfric, "libero_convention", slide_below=slide_lo, slide_above=slide_hi)),
    ):
        gates[key] = fn()
        print(f"  [{'PASS' if gates[key].passed else 'FAIL'}] {key:<11} "
              f"{gates[key].detail}", flush=True)

    asset = IngestedAsset(
        name=name, geometry_hash=gh, visual_mesh_sha256=vis_sha,
        source=SourceRef(
            source="ycb", upstream_lineage=["YCB"], license_code=YCB_LICENSE,
            license_scope="assets", redistributable=True,
            upstream_url=YCB_URL + tgz.name, archive_sha256=archive_sha,
            retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat()),
        units=YCB_UNITS,
        collision=CollisionProvenance(
            method="coacd", collision_hash=AR.collision_hash([str(p) for p in parts]),
            part_count=len(parts), derived_from=gh, params_sha256=params_sha),
        physics=PhysicsProvenance(
            mass_kg=mass, mass_source="density_assumed",
            density_kg_m3=LIBERO_DENSITY, friction=gfric,
            friction_source="libero_convention", inertia_source="mujoco_compiled"),
        render=RenderAvailability(
            has_texture=tex is not None, has_uv=facts["has_uv"],
            cpu_render_ok=False, mjwarp_render_ok=False,
            texture_files=[tex.name] if tex else []),
        libero=LiberoInterfaceBinding(
            mjcf_path_rel=str(mjcf), mjcf_sha256=sha256_file(str(mjcf)),
            body_name=name,
            sites_present={s: True for s in
                           ("bottom_site", "top_site", "horizontal_radius_site")},
            joint_type="free", robosuite_object_class="MujocoXMLObject",
            visual_geom_group=1, collision_geom_group=0),
        gates=gates, n_vertices=facts["n_vertices"],
        extents_m=tuple(float(x) for x in facts["extents"]))

    # Identity admission is the authoritative seam.  Do it before mutating the
    # compatibility registry so a refused identity cannot leak into its saved
    # output when the caller catches the exception and continues the batch.
    AR.record_ingested_asset_identity(
        identity_ledger,
        record_prefix=f"ycb:{ycb_id}",
        source="ycb",
        benchmark="YCB",
        upstream_lineage=["YCB"],
        geometry_hash=gh,
        collision_hash=asset.collision.collision_hash,
        object_id_namespace="YCB",
        canonical_object_id=ycb_id,
        source_object_id=ycb_id,
    )
    registry.add(gh, source="ycb", upstream_lineage=["YCB"], license=YCB_LICENSE,
                 derived_from=None, scale=1.0, name=name,
                 n_vertices=facts["n_vertices"],
                 descriptor=AR.geometry_descriptor(AR._load_vertices(str(obj))).tolist(),
                 collision_hash=asset.collision.collision_hash,
                 mjcf_sha256=asset.libero.mjcf_sha256,
                 visual_mesh_sha256=vis_sha,
                 upstream_archive_sha256=archive_sha)
    return asset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ycb-root", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument(
        "--identity-ledger",
        help="unified identity ledger (default: REGISTRY.identity.json)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--coacd-profile", choices=tuple(COACD_PROFILES),
                    default="standard",
                    help="producer threshold ladder + hull cap (default: standard)")
    ap.add_argument("--auto-route", action="store_true",
                    help="if the standard ladder hits the hull cap or exhausts, "
                         "re-run once in thin_wall or complex_rigid")
    a = ap.parse_args()

    work = Path(a.work).expanduser().resolve(); work.mkdir(parents=True, exist_ok=True)
    reg = AR.AssetRegistry(a.registry)
    identity_path = AR.identity_ledger_path(a.registry, a.identity_ledger)
    identity_ledger = AR.IdentityLedger(identity_path)
    tgzs = sorted(Path(a.ycb_root).expanduser().glob("*_google_16k.tgz"))
    if a.limit:
        tgzs = tgzs[:a.limit]
    man = SourceIngestManifest(source="ycb")
    failures = []
    rejections = []
    for t in tgzs:
        sha = sha256_file(str(t))
        try:
            asset = ingest_one(t, work, reg, identity_ledger, sha,
                               coacd_profile=a.coacd_profile,
                               auto_route=a.auto_route)
            man.assets[asset.name] = asset
        except AssetRejected as exc:
            print(f"  !! {t.name}: {exc.reason_code}: {exc.detail}", flush=True)
            rejections.append({"archive": t.name, "reason_code": exc.reason_code,
                               "detail": exc.detail})
        except Exception as exc:                                   # noqa: BLE001
            print(f"  !! {t.name}: {type(exc).__name__}: {exc}", flush=True)
            failures.append((t.name, f"{type(exc).__name__}: {exc}"))
    reg.save()
    print(f"identity ledger: {identity_path}")
    ladder_notes = {}
    for t in tgzs:
        ycb_id = t.name.replace("_google_16k.tgz", "")
        ladder_file = work / "coacd" / ycb_id / "ladder.json"
        if ladder_file.exists():
            ladder_notes[f"ycb_{ycb_id}"] = json.loads(ladder_file.read_text())
    man.notes = json.dumps({"failures": failures, "rejections": rejections,
                            "coacd_ladder": ladder_notes},
                           ensure_ascii=False)
    man.to_json(a.out)
    print(f"\ningested {len(man.assets)} / {len(tgzs)};  failures: {len(failures)};  rejected: {len(rejections)}")
    for n, a2 in man.assets.items():
        bad = ([f"MISSING:{g}" for g in REQUIRED_CPU_GATES if g not in a2.gates]
               + [g for g, r in a2.gates.items() if not r.passed])
        assert (not bad) == passed_gate_set(a2.gates, REQUIRED_CPU_GATES)
        print(f"  {n:<26} gates 1-7: {'ALL PASS' if not bad else 'FAIL ' + str(bad)}")


if __name__ == "__main__":
    main()
