# 每件对象 MJCF 里写死的 scale 与视觉 msh 的原始包围盒。
# 生成资产必须先归一到与原 msh 同一尺度，否则 scale 一乘就走形。
import glob, os, re, sys
sys.path.insert(0, "/root")
from msh_io import read_msh

A = "/root/openvla-oft/LIBERO/libero/libero/assets"
CATS = """akita_black_bowl alphabet_soup basket black_book butter chefmate_8_frypan
chocolate_pudding cream_cheese ketchup milk moka_pot orange_juice plate
porcelain_mug red_coffee_mug tomato_sauce white_yellow_mug wine_bottle""".split()
print(f"{'对象':24s} {'scale':22s} {'msh 包围盒 (原始单位)':32s} 实际尺寸 m")
for c in CATS:
    dirs = [d for d in glob.glob(os.path.join(A, "**", c), recursive=True) if os.path.isdir(d)]
    if not dirs:
        print(f"{c:24s} 未找到"); continue
    d = dirs[0]
    for xml in sorted(glob.glob(os.path.join(d, "*.xml"))):
        txt = open(xml).read()
        for m in re.finditer(r'<mesh file="(visual/[^"]+\.msh)"[^>]*scale="([^"]+)"', txt):
            rel, sc = m.group(1), m.group(2)
            s = [float(x) for x in sc.split()]
            p = os.path.join(d, rel)
            if not os.path.exists(p):
                continue
            v = read_msh(p)["vert"]
            ext = (v.max(0) - v.min(0))
            real = ext * s
            tag = f"{c}/{os.path.basename(rel)[:-8]}"
            print(f"{tag:24s} {sc:22s} "
                  f"[{ext[0]:.3f} {ext[1]:.3f} {ext[2]:.3f}]{'':10s} "
                  f"[{real[0]:.3f} {real[1]:.3f} {real[2]:.3f}]")
