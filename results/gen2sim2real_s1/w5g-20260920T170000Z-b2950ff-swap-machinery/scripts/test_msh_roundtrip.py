# 往返测试：读 LIBERO 自带的 msh，原样写回，逐字节比对。
# 字节相同才说明格式判读正确——大小对上只是必要条件。
import hashlib, sys, glob, os
sys.path.insert(0, "/root")
from msh_io import read_msh, write_msh

A = "/root/openvla-oft/LIBERO/libero/libero/assets"
targets = sorted(glob.glob(os.path.join(A, "**", "visual", "*_vis.msh"), recursive=True))
print(f"共 {len(targets)} 个 msh")
bad = 0
for p in targets:
    try:
        m = read_msh(p)
    except Exception as e:
        print(f"  读失败 {os.path.relpath(p, A)}: {e}"); bad += 1; continue
    out = "/tmp/rt.msh"
    write_msh(out, m["vert"], m["norm"], m["uv"], m["face"])
    a = hashlib.md5(open(p, "rb").read()).hexdigest()
    b = hashlib.md5(open(out, "rb").read()).hexdigest()
    if a != b:
        print(f"  字节不一致 {os.path.relpath(p, A)}"); bad += 1
print("不一致/失败:", bad)
print("结论:", "格式判读正确，全部逐字节往返一致" if bad == 0 else "格式判读有误")
