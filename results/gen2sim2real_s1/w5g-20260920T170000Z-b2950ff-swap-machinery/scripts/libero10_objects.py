# libero_10 的可动对象并集：计划里 "18 件" 这个数是按 goal+10 并集算的，
# 现在实验改成只跑 libero_10，资产预算的分母要重算。
import glob, os, re, collections
root = "/root/openvla-oft/LIBERO/libero/libero/bddl_files/libero_10"
files = sorted(glob.glob(os.path.join(root, "*.bddl")))
print("bddl 文件数:", len(files))
objs = collections.Counter()
for f in files:
    txt = open(f).read()
    m = re.search(r"\(:objects(.*?)\n\s*\)", txt, re.S)
    if not m:
        continue
    for line in m.group(1).strip().splitlines():
        line = line.strip()
        if not line or "-" not in line:
            continue
        names, _, cat = line.partition("-")
        cat = cat.strip()
        for n in names.split():
            objs[cat] += 1
for cat, c in sorted(objs.items()):
    print(f"  {cat:40s} {c}")
print("不同类别数:", len(objs))
