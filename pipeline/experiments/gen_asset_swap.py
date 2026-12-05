#!/usr/bin/env python3
"""Swap generated assets into LIBERO objects: visual, texture, collision, mass, check.

The Gen2Sim2Real round ran every condition through a dozen box-local scripts with
``/root`` paths written in; this is the same sequence as one entry point whose
inputs are all arguments.  Its steps are the ones the round converged on:

    1. refuse unless the named objects are byte-identical to the backup
    2. per object: pose + write visual msh (``libero_visual_swap.replace_object_visual``)
                   + replace the right texture (``swap_texture``)
    3. collision for every XML of the swapped objects, CoACD standard tier, one
       single-threaded process per object (``libero_coacd_rewrite.rewrite_many``)
    4. pin each XML's scene mass to the backup original's (``pin_mass``)
    5. compile each object's main XML with MuJoCo

One object's failure is recorded and the batch goes on -- a batch that stops at the
first bad asset says nothing about the rest.  The record is ``<run-dir>/swap.json``.

Manifest (JSON)::

    {"objects": {"basket": {"mesh": ".../basket_textured.obj",
                            "texture": ".../basket_textured.jpg",
                            "generator": "hunyuan3d-2.1"}, ...}}

The mesh must carry per-vertex UVs and be within the face budget (pre-decimate
Seed3D output with a UV-preserving tool); the generator name selects the up-axis
convention and must be one ``gen_asset_pose.UP_CONVENTION`` knows.

``OMP_NUM_THREADS=1`` must be set in the environment that launches ``swap``.
``--assets`` defaults to LIBERO's configured asset directory; ``--backup`` has no
default on purpose -- a restore source is not something to guess.
"""
from __future__ import annotations

import argparse
import json
import os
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

import libero_asset_backup as BK  # noqa: E402
import libero_coacd_rewrite as CR  # noqa: E402
import libero_visual_swap as VS  # noqa: E402


def default_assets() -> str | None:
    try:
        from libero.libero import get_libero_path
        return get_libero_path("assets")
    except Exception:  # noqa: BLE001 -- LIBERO absent: the flag becomes required
        return None


def load_manifest(path: str | Path) -> dict[str, dict]:
    objs = json.loads(Path(path).read_text())["objects"]
    for name, spec in objs.items():
        for k in ("mesh", "generator"):
            if k not in spec:
                raise ValueError(f"manifest: {name} lacks {k!r}")
    return objs


def cmd_swap(a) -> int:
    CR.require_single_thread()
    objs = load_manifest(a.manifest)
    dirty = BK.diff_objects(a.assets, a.backup, objs)
    if dirty and not a.allow_dirty:
        print(f"refusing: {len(dirty)} files differ from the backup, e.g. {dirty[:3]}; run restore first")
        return 2
    run_dir = Path(a.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}
    from libero_asset_mass import simulated_mass_kg

    for name, spec in objs.items():
        t0 = time.time()
        try:
            d = BK.object_dir(a.assets, name)
            xml = d / f"{name}.xml"
            rec = VS.replace_object_visual(xml, spec["mesh"], generator=spec["generator"],
                                           backup_dir=run_dir / "swap_backup" / name)
            if spec.get("texture"):
                rec = VS.swap_texture(xml, spec["texture"], rec, backup_dir=run_dir / "swap_backup" / name)
            rows[name] = {"ok": True, "visual": rec.as_dict(), "seconds": round(time.time() - t0, 1)}
            print(f"  {name:20s} yaw {rec.yaw:3d}{' (flat)' if rec.flat else ''}  score {rec.score:.4f}  "
                  f"texture {'swapped' if rec.texture_swapped else 'kept'}", flush=True)
        except Exception as exc:  # noqa: BLE001 -- recorded per object, batch continues
            rows[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                          "trace": traceback.format_exc(limit=3)}
            print(f"  {name:20s} FAILED {type(exc).__name__}: {exc}", flush=True)

    ok = [n for n, r in rows.items() if r["ok"]]
    xmls = [x for n in ok for x in sorted(BK.object_dir(a.assets, n).glob("*.xml"))]
    t0 = time.time()
    for res in CR.rewrite_many(xmls, workers=a.workers):
        name = next(n for n in ok if Path(res.xml).parent == BK.object_dir(a.assets, n))
        rows[name].setdefault("collision", []).append(res.__dict__)
    print(f"  collision: {len(xmls)} XML in {time.time() - t0:.0f}s", flush=True)

    import mujoco
    for name in ok:
        d = BK.object_dir(a.assets, name)
        bdir = Path(a.backup) / d.relative_to(a.assets)
        for xml in sorted(d.glob("*.xml")):
            try:
                target = simulated_mass_kg(bdir / xml.name)["mass_kg"]
                got = VS.pin_mass(xml, target)
                rows[name].setdefault("mass", {})[xml.name] = {"target": target, "got": got}
            except Exception as exc:  # noqa: BLE001 -- orphan XMLs that never compiled
                rows[name].setdefault("mass", {})[xml.name] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            mujoco.MjModel.from_xml_path(str(d / f"{name}.xml")); rows[name]["loads"] = True
        except Exception as exc:  # noqa: BLE001
            rows[name]["loads"] = False; rows[name]["ok"] = False
            rows[name]["error"] = f"load: {type(exc).__name__}: {exc}"

    (run_dir / "swap.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    bad = [n for n, r in rows.items() if not r["ok"]]
    print(f"swapped {len(rows) - len(bad)}/{len(rows)}" + (f"; failed: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


def _names(a) -> list[str]:
    if a.manifest:
        return list(load_manifest(a.manifest))
    return [n for n in a.objects.split(",") if n]


def cmd_restore(a) -> int:
    names = _names(a)
    print(BK.restore(a.assets, a.backup, names))
    left = BK.diff_objects(a.assets, a.backup, names)
    print("restored" if not left else f"still differs: {left[:5]}")
    return 0 if not left else 1


def cmd_status(a) -> int:
    left = BK.diff_objects(a.assets, a.backup, _names(a))
    print("identical to backup" if not left else "\n".join(left))
    return 0 if not left else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("swap", "restore", "status"):
        p = sub.add_parser(n)
        p.add_argument("--assets", default=default_assets(), required=default_assets() is None)
        p.add_argument("--backup", required=True)
        p.add_argument("--manifest", default="" if n != "swap" else None, required=n == "swap")
        if n != "swap":
            p.add_argument("--objects", default="")
    sub.choices["swap"].add_argument("--run-dir", required=True)
    sub.choices["swap"].add_argument("--workers", type=int, default=8)
    sub.choices["swap"].add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    return {"swap": cmd_swap, "restore": cmd_restore, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
