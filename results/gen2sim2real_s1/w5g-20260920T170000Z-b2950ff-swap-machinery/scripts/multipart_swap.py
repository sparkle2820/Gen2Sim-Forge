# -*- coding: utf-8 -*-
"""多部件对象只换主体，其余部件保留原件。

C6 里 wine_bottle 的 3 个 msh、moka_pot 的 2 个都被**同一个生成件覆盖**——
瓶塞、标签、瓶身全变成整瓶几何，瓶塞位置多出一整个瓶子。
带柄多孔类在 C6 里 0/6，这是其中一个可直接消除的原因。

规则：把该对象 MJCF 里体积最大的视觉 msh 认作主体，只替换它；
其余部件（标签、瓶塞、把手）保留原件。
判据用体积而非文件名——文件名规律在 18 件里并不统一
（wine_bottle_red_main / moka_pot_body / textured）。
"""
import glob, json, os, sys
import numpy as np
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from msh_io import read_msh
from libero_swap import CATS, object_dir


def parts_of(name):
    """返回该对象主 XML 引用的全部 msh 及其体积代理（包围盒体积 x scale^3）。"""
    d = object_dir(name)
    xml = os.path.join(d, name + ".xml")
    if not os.path.exists(xml):
        return []
    root = ET.parse(xml).getroot()
    out = []
    for m in root.iter("mesh"):
        f = m.get("file", "")
        if not f.endswith(".msh"):
            continue
        p = os.path.join(d, f)
        if not os.path.exists(p):
            continue
        v = read_msh(p)["vert"]
        ext = v.max(0) - v.min(0)
        s = np.prod([float(x) for x in m.get("scale", "1 1 1").split()])
        out.append(dict(file=f, path=p, name=m.get("name"),
                        bbox_vol=float(np.prod(ext)) * float(s)))
    return out


def main():
    print(f"{'对象':20s} {'部件':>4s}  {'主体':38s} {'占比':>6s}")
    print("-" * 78)
    plan = {}
    for name in CATS:
        ps = parts_of(name)
        if not ps:
            continue
        ps.sort(key=lambda r: -r["bbox_vol"])
        total = sum(r["bbox_vol"] for r in ps) or 1.0
        main_p = ps[0]
        frac = main_p["bbox_vol"] / total
        plan[name] = dict(main=main_p["file"],
                          others=[r["file"] for r in ps[1:]],
                          main_fraction=round(frac, 3))
        tag = "" if len(ps) == 1 else f"  其余 {len(ps)-1} 个保留原件"
        print(f"{name:20s} {len(ps):4d}  {main_p['file']:38s} {frac*100:5.1f}%{tag}")
    json.dump(plan, open("/root/multipart_plan.json", "w"), indent=1, ensure_ascii=False)
    multi = {k: v for k, v in plan.items() if v["others"]}
    print(f"\n多部件对象 {len(multi)} 件: {sorted(multi)}")
    print("写入 /root/multipart_plan.json")


if __name__ == "__main__":
    main()
