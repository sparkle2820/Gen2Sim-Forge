"""Does the co-adaptation gain hold outside libero_spatial/task0?

Paired by (task, seed): base and coad at the same rep index ran the same SEED,
so the same 384 initial states.  Report the paired difference per task and the
sign consistency across tasks -- direction agreement is the usable statistic
here, not the ratio (a lesson this project has already paid for once).

Also prints the CPU reference per task, because the question is not "did it go
up" but "did it close the gap to the authoritative evaluation".
"""
import glob, json, os, statistics as st
from itertools import combinations

ROOT = "<artifacts-root>/crosstask_20260808"
# cp1400 CPU strict, libero_spatial, official eval loop, n=50
CPU = {0: 90, 1: 100, 2: 88, 3: 100, 4: 78, 5: 82, 6: 100, 7: 98, 8: 92, 9: 98}
N = 384

def load(task, tag):
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/libero_spatial_t{task}/{tag}/rep*/L4.json")):
        rep = int(os.path.basename(os.path.dirname(f)).replace("rep", ""))
        out[rep] = json.load(open(f))["official_successes"]
    return out

tasks = sorted({int(os.path.basename(d).split("_t")[1])
                for d in glob.glob(f"{ROOT}/libero_spatial_t*")})

print(f"{'task':>5} {'CPU':>6} | {'base':>16} | {'coad':>16} | {'Δ pp':>7} | {'配对同向':>9}")
print("-" * 78)
rows = []
for t in tasks:
    b, c = load(t, "base"), load(t, "coad")
    common = sorted(set(b) & set(c))
    if not common:
        print(f"{t:>5} {CPU.get(t,'?'):>5}% | "
              f"base k={len(b)} coad k={len(c)} — 无配对，跳过")
        continue
    bm = st.mean(b[r] for r in common); cm = st.mean(c[r] for r in common)
    d = (cm - bm) / N * 100
    up = sum(1 for r in common if c[r] > b[r])
    rows.append((t, bm, cm, d, up, len(common)))
    print(f"{t:>5} {CPU.get(t,'?'):>5}% | "
          f"{bm:6.1f}/{N} = {bm/N*100:5.1f}% | "
          f"{cm:6.1f}/{N} = {cm/N*100:5.1f}% | "
          f"{d:+6.1f} | {up}/{len(common)}")

if rows:
    print("-" * 78)
    ups = sum(1 for *_, u, n in rows if u == n)
    pos = sum(1 for _, _, _, d, _, _ in rows if d > 0)
    print(f"\n任务级方向一致性: {pos}/{len(rows)} 个任务上共适应更好")
    print(f"逐 seed 全部同向的任务: {ups}/{len(rows)}")
    print(f"Δ 中位 {st.median(r[3] for r in rows):+.1f}pp   "
          f"均值 {st.mean(r[3] for r in rows):+.1f}pp   "
          f"（两个都报：N 小时中位比均值噪）")
    print("\n与 CPU 的剩余落差（保真门看这一列，门槛 7pp）:")
    for t, bm, cm, d, u, n in rows:
        gap = CPU.get(t, float('nan')) - cm / N * 100
        flag = "通过" if abs(gap) <= 7 else "未通过"
        print(f"  task{t}: CPU {CPU.get(t)}% − 共适应 {cm/N*100:.1f}% = {gap:+.1f}pp  {flag}")
