"""Does decimation belong BEFORE the watertight repair instead of after?

After the repair it tears the surface open: the repaired meshes are high-genus
(Euler -112 and 486, from the voxel remesh's tunnels) and collapsing those
tunnels produces non-manifold edges that neither merging nor hole-filling
closes. That kills the ordering the plan assumes.

Before the repair the argument reverses. The voxel remesh's output size is set
by the PITCH, not by the input face count, and it closes whatever it is given --
that is its whole job. So decimating first should cost input time and nothing
else. Measured against the undecimated repair as the reference.
"""
import json, time
import numpy as np, trimesh
from pathlib import Path
from scipy.spatial import cKDTree

GT = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/tomato_sauce/textured.obj"
GEN = "/root/w5_gen/tomato_sauce_seed43.glb"
N = 30000


def biggest(p):
    sc = trimesh.load(p, process=False)
    g = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    m = max((x for x in g if isinstance(x, trimesh.Trimesh)), key=lambda x: len(x.faces))
    m = m.copy(); m.merge_vertices(); return m


def repair(m, div=256):
    pitch = float(np.linalg.norm(m.bounds[1]-m.bounds[0]))/div
    surf = m.voxelized(pitch=pitch)
    t = time.perf_counter()
    vg = m.voxelized(pitch=pitch).fill(method="base")
    r = vg.marching_cubes; r.apply_transform(vg.transform)
    return r, time.perf_counter()-t, surf.filled_count, vg.filled_count


def dev(a, b):
    ta, tb = cKDTree(np.asarray(a.vertices)), cKDTree(np.asarray(b.vertices))
    pa = np.asarray(trimesh.sample.sample_surface(a, N, seed=0)[0])
    pb = np.asarray(trimesh.sample.sample_surface(b, N, seed=0)[0])
    d1, _ = tb.query(pa); d2, _ = ta.query(pb)
    return d1.mean()*1000, d1.max()*1000, d2.mean()*1000, d2.max()*1000


out = []
for tag, path, scale in (("benchmark", GT, 0.01), ("generated", GEN, 0.0875762)):
    raw = biggest(path); raw.apply_scale(scale)
    ref, ref_s, sv, fv = repair(raw)
    print("%-10s raw %7df -> repair %.1fs -> %7df wt=%-5s vol %.2f cm^3"
          % (tag, len(raw.faces), ref_s, len(ref.faces), ref.is_watertight,
             abs(ref.volume)*1e6), flush=True)
    rows = []
    for tgt in (60000, 20000, 5000):
        if tgt >= len(raw.faces):
            continue
        t = time.perf_counter()
        d = raw.simplify_quadric_decimation(face_count=tgt)
        dec_s = time.perf_counter()-t
        rep, rep_s, sv2, fv2 = repair(d)
        m1, x1, m2, x2 = dev(ref, rep)
        rows.append({"target": tgt, "decimate_s": round(dec_s, 2),
                     "pre_faces": int(len(d.faces)),
                     "pre_watertight": bool(d.is_watertight),
                     "repair_s": round(rep_s, 1),
                     "post_faces": int(len(rep.faces)),
                     "post_watertight": bool(rep.is_watertight),
                     "volume_cm3": float(abs(rep.volume)*1e6),
                     "vs_reference_mm": {"ref_to_dec_mean": m1, "ref_to_dec_max": x1,
                                         "dec_to_ref_mean": m2, "dec_to_ref_max": x2}})
        print("   dec->%6d %5.2fs (wt=%-5s) -> repair %5.1fs -> %7df wt=%-5s "
              "vol %7.2f cm^3  dev mean %.3f/%.3f mm max %.3f/%.3f mm"
              % (tgt, dec_s, d.is_watertight, rep_s, len(rep.faces),
                 rep.is_watertight, abs(rep.volume)*1e6, m1, m2, x1, x2), flush=True)
    out.append({"tag": tag, "reference": {"faces": int(len(ref.faces)),
                                          "repair_s": round(ref_s, 1),
                                          "volume_cm3": float(abs(ref.volume)*1e6)},
                "rows": rows})
Path("/root/w5_decimate/decimate_before.json").write_text(json.dumps(out, indent=1))
print("\nwrote /root/w5_decimate/decimate_before.json")
