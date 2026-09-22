import os, sys, glob
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir
n = 0
for name in CATS:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    n += len(xs)
    if len(xs) != 1:
        print(f"{name}: {len(xs)} 个 xml -> {[os.path.basename(p) for p in xs]}")
print(f"合计 xml {n} 个（CATS {len(CATS)} 项）")
