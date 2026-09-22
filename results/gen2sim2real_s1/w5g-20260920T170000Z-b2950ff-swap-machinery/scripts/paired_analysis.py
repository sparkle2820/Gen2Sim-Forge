#!/usr/bin/env python3
# 配对分析：所有 C 系列评测共用同一组冻结 init_states、同一 task order [0..9]、
# 每任务 3 局，因此第 k 集在所有条件下是同一个初始状态。
# 这意味着条件之间是**配对**的，不确定性由翻转集数决定（McNemar），
# 而不是独立二项抽样的 5.5 pp 标准误。
import re, glob, os, json, math
from math import comb

RUNS = [
    ("baseline", "/root/openvla-oft/experiments/logs/EVAL-libero_10-openvla-2026_09_20-17_30_35.txt"),
    ("C1b",  "/root/m2_c1b_20260920_182257.log"),
    ("C2",   "/root/m2_c2_20260921_034538.log"),
    ("C3",   "/root/m2_c3_20260921_042039.log"),
    ("C4",   "/root/m2_c4_20260921_062821.log"),
    ("C5",   "/root/m2_c5_20260921_071429.log"),
    ("C6",   "/root/m2_c6_20260921_095208.log"),
    ("C7",   "/root/m2_c7_20260921_105307.log"),
    ("C8",   "/root/m2_c8_20260922_074926.log"),
    ("C9",   "/root/m2_c9_20260922_085036.log"),
    ("C10",  "/root/m2_c10_20260922_114742.log"),
]

PAT = re.compile(r"episode=(\d+)--success=(True|False)--task=([A-Za-z0-9_]+)")

def parse(path):
    """返回 {episode_index: (success_bool, task_slug)}，按全局集号。"""
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path, errors="replace"):
        for m in PAT.finditer(line):
            ep = int(m.group(1)); ok = m.group(2) == "True"; task = m.group(3)
            # 日志是追加式的，同一集号若重复出现取最后一次
            out[ep] = (ok, task)
    return out or None

data = {}
for name, path in RUNS:
    d = parse(path)
    if d is None:
        print(f"[缺] {name}: {path}")
        continue
    data[name] = d

print("=" * 78)
print("1. 每个条件的逐集结果是否可对齐")
print("=" * 78)
ref_tasks = None
for name, d in data.items():
    eps = sorted(d)
    tasks = [d[e][1] for e in eps]
    succ = sum(1 for e in eps if d[e][0])
    flag = ""
    if ref_tasks is None and len(eps) == 30:
        ref_tasks = tasks
    elif ref_tasks is not None and tasks != ref_tasks:
        flag = "  ← 任务序列与参照不一致！"
    print(f"{name:9s} 集数 {len(eps):2d}  成功 {succ:2d}  集号 {min(eps)}..{max(eps)}{flag}")

# 只保留 30 集完整的条件
full = {k: v for k, v in data.items() if len(v) == 30}
print(f"\n完整 30 集的条件: {', '.join(full)}")

def vec(name):
    return [full[name][e][0] for e in range(1, 31)]

def mcnemar(a, b):
    """a,b 为等长布尔列表。返回 (b_only, c_only, 双侧精确 p)。"""
    bb = sum(1 for x, y in zip(a, b) if x and not y)   # a 成功 b 失败
    cc = sum(1 for x, y in zip(a, b) if y and not x)   # b 成功 a 失败
    n = bb + cc
    if n == 0:
        return bb, cc, 1.0
    k = min(bb, cc)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return bb, cc, min(1.0, p)

print()
print("=" * 78)
print("2. 关键对比的配对检验（McNemar 精确，双侧）")
print("=" * 78)
print(f"{'对比':28s} {'差值':>8s} {'退步':>5s} {'改善':>5s} {'翻转':>5s} {'p':>8s}  判定")
COMPARES = [
    ("baseline", "C8",  "纹理效应"),
    ("baseline", "C10", "碰撞体(C10)"),
    ("baseline", "C2",  "碰撞体(工厂)"),
    ("C2",  "C10", "选择性平面化增益"),
    ("C2",  "C9",  "几何类型(网格 vs OBB)"),
    ("C10", "C9",  "平面化 vs 同分解OBB"),
    ("C2",  "C6",  "生成几何+纹理叠加"),
    ("C6",  "C7",  "仅主件替换"),
]
rows = []
for x, y in [(c[0], c[1]) for c in COMPARES]:
    pass
for x, y, label in COMPARES:
    if x not in full or y not in full:
        print(f"{label:28s}  （缺条件 {x if x not in full else y}）")
        continue
    a, b = vec(x), vec(y)
    bb, cc, p = mcnemar(a, b)
    d = sum(b) - sum(a)
    sig = "显著" if p < 0.05 else ("边缘" if p < 0.10 else "不可分辨")
    print(f"{label+' '+x+'→'+y:28s} {d:+8d} {bb:5d} {cc:5d} {bb+cc:5d} {p:8.4f}  {sig}")
    rows.append(dict(label=label, a=x, b=y, delta=d, worse=bb, better=cc, flips=bb+cc, p=p, sig=sig))

print()
print("=" * 78)
print("3. 对照：若误当作独立样本，二项标准误是多少")
print("=" * 78)
for name in ("baseline", "C8", "C10", "C2"):
    if name not in full: continue
    s = sum(vec(name)); pth = s / 30
    se = math.sqrt(pth * (1 - pth) / 30) * 100
    print(f"{name:9s} {s:2d}/30 = {pth*100:5.1f}%   独立二项 SE = {se:4.1f} pp")

print()
print("=" * 78)
print("4. 逐任务分解（哪些任务在 C2/C10 崩掉）")
print("=" * 78)
tasks = []
for e in range(1, 31):
    t = full["baseline"][e][1]
    if t not in tasks: tasks.append(t)
hdr = f"{'任务':48s}"
names = [n for n in ("baseline", "C8", "C10", "C9", "C2", "C6") if n in full]
for n in names: hdr += f"{n:>9s}"
print(hdr)
for ti, t in enumerate(tasks):
    eps = [e for e in range(1, 31) if full["baseline"][e][1] == t]
    line = f"{t[:46]:48s}"
    for n in names:
        s = sum(1 for e in eps if full[n][e][0])
        line += f"{s:>6d}/{len(eps)}"
    print(line)

json.dump({k: [full[k][e][0] for e in range(1, 31)] for k in full},
          open("/root/paired_matrix.json", "w"), indent=1)
json.dump(rows, open("/root/paired_tests.json", "w"), ensure_ascii=False, indent=1)
print("\n矩阵已写入 /root/paired_matrix.json")
