"""Do the visible, textured meshes carry UVs?

MJWarp render.py:80 defaults uv=(0,0) and only overwrites it from
mesh_texcoord/mesh_facetexcoord, so a textured mesh with no texcoords renders as
one flat texel.  That is exactly the shape of defect B (libero_object only,
gain<1, R>G>B, affine explains 70-84%).

First version filtered geom_group in (0,2) and found "0 visible textured geoms"
in every suite -- a clean-looking 0% computed over an empty set.  robosuite puts
visual geoms in group 1.  So this version prints the full population first and
derives the verdict from it, rather than trusting one filter.
"""
import os, sys, collections
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np, mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suites = sys.argv[1:] or ["libero_object", "libero_spatial", "libero_goal"]
bd = benchmark.get_benchmark_dict()

for suite in suites:
    ts = bd[suite]()
    task = ts.get_task(0)
    xml = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=xml, camera_heights=64, camera_widths=64)
    env.reset()
    m = env.env.sim.model._model

    by_group = collections.Counter()
    for g in range(m.ngeom):
        by_group[int(m.geom_group[g])] += 1

    rows, no_uv = [], collections.Counter()
    n_mesh_tex = n_mesh_tex_nouv = 0
    for g in range(m.ngeom):
        mat = int(m.geom_matid[g])
        if mat < 0:
            continue
        texid = np.atleast_1d(m.mat_texid[mat]).reshape(-1)
        rgb = int(texid[1]) if texid.size > 1 else int(texid[0])
        if rgb < 0:
            continue
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mid = int(m.geom_dataid[g])
        ntc = int(m.mesh_texcoordnum[mid])
        n_mesh_tex += 1
        if ntc == 0:
            n_mesh_tex_nouv += 1
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh{mid}"
            no_uv[nm] += 1

    print(f"\n=== {suite} task0 ===")
    print(f"  ngeom={m.ngeom}  按 group: {dict(sorted(by_group.items()))}")
    print(f"  带 RGB 纹理的【网格】geom: {n_mesh_tex}")
    if n_mesh_tex == 0:
        print("  ⚠ 分母为 0 —— 该套件里没有带纹理的网格 geom，本判据对它不适用")
    else:
        print(f"  其中【无 UV】: {n_mesh_tex_nouv}  = {100*n_mesh_tex_nouv/n_mesh_tex:.1f}%")
        for n, c in no_uv.most_common(15):
            print(f"     无UV: {n} x{c}")
    env.close()
