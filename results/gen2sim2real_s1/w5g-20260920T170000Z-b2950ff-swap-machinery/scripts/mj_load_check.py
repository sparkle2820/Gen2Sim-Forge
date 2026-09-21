# -*- coding: utf-8 -*-
"""改写后每个对象 XML 能否被 MuJoCo 加载。
不过这一关就直接跑 eval，会在第 1 局炸掉并浪费 7B 加载时间。
"""
import glob, os, sys, traceback
import mujoco
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir

ok = bad = 0
for name in CATS:
    for xml in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        try:
            m = mujoco.MjModel.from_xml_path(xml)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            print(f"  OK   {os.path.basename(xml):32s} geom={m.ngeom} mesh={m.nmesh}")
            ok += 1
        except Exception as e:
            print(f"  FAIL {os.path.basename(xml):32s} {type(e).__name__}: {str(e)[:160]}")
            bad += 1
print(f"加载通过 {ok}，失败 {bad}")
sys.exit(1 if bad else 0)
