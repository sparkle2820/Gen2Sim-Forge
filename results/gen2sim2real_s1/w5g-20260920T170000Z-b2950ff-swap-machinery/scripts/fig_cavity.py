#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""碰撞体验收图：中心线占据剖面（原始 vs C11），不依赖相机角度。

为什么不用渲染做主图：本轮已两次被渲染角度骗过（把开口件读成闭盒）。
剖面是数字，深腔在任何视角下都不会变成顶盖。
"""
import os, sys, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root")
src = open("/root/c11_gate.py").read().split("rows = []")[0]
ns = {}; exec(compile(src, "c11_gate", "exec"), ns)
collider_meshes = ns["collider_meshes"]
from libero_swap import CATS, object_dir, ASSETS, BACKUP

N = 240
SHOW = ["basket", "akita_black_bowl", "white_yellow_mug", "red_coffee_mug",
        "porcelain_mug", "plate", "chefmate_8_frypan", "moka_pot",
        "alphabet_soup", "butter"]

def profile(meshes):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    c = (lo + hi) / 2.0
    zs = np.linspace(hi[2], lo[2], N)
    pts = np.column_stack([np.full(N, c[0]), np.full(N, c[1]), zs])
    solid = np.zeros(N, bool)
    for m in meshes:
        try: solid |= m.contains(pts)
        except Exception: pass
    vol = sum(float(m.volume) for m in meshes) * 1e6
    return solid, float(hi[2] - lo[2]) * 1000, len(meshes), vol

rows = []
for name in SHOW:
    xs = sorted(glob.glob(os.path.join(object_dir(name), "*.xml")))
    if not xs: continue
    x = xs[0]; bx = os.path.join(BACKUP, os.path.relpath(x, ASSETS))
    try:
        o = profile(collider_meshes(bx)); c = profile(collider_meshes(x))
    except Exception as e:
        print(f"{name}: {e}"); continue
    rows.append((name, o, c))

n = len(rows)
fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(2.05 * ((n + 1) // 2), 7.4), dpi=170)
axes = np.atleast_1d(axes).ravel()
for ax, (name, o, c) in zip(axes, rows):
    zo = np.linspace(1, 0, N); zc = np.linspace(1, 0, N)
    ax.fill_betweenx(zo, 0, o[0].astype(float), color="#3d6fb4", alpha=0.75, step="mid", lw=0)
    ax.fill_betweenx(zc, 1.15, 1.15 + c[0].astype(float), color="#c9443a", alpha=0.75, step="mid", lw=0)
    ax.set_xlim(-0.12, 2.4); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0.5, 1.65]); ax.set_xticklabels(["orig", "C11"], fontsize=8.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["bottom", "top"], fontsize=7.4)
    co = 1 - o[0].mean(); cc = 1 - c[0].mean()
    ax.set_title(f"{name}\n{o[2]}->{c[2]} hulls, {o[3]:.0f}->{c[3]:.0f} cm3",
                 fontsize=7.9, pad=4)
    ax.text(0.5, -0.115, f"{co*100:.0f}% empty", ha="center", fontsize=7.4,
            color="#3d6fb4", transform=ax.transAxes)
    ax.text(0.82, -0.115, f"{cc*100:.0f}%", ha="center", fontsize=7.4,
            color="#c9443a", transform=ax.transAxes)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
for ax in axes[len(rows):]: ax.axis("off")
fig.suptitle("Collider centre-line occupancy: original vs C11 (per-object hull budget)\n"
             "filled = solid along the object's vertical centre line. Measured, not rendered --\n"
             "a deep cavity reads as a lid from the wrong camera angle.",
             fontsize=10.6, y=1.045)
fig.tight_layout()
out = "/root/fig_c11_cavity.png"
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("写出", out, os.path.getsize(out)//1024, "KB")
json.dump([{"obj": r[0], "orig_hulls": r[1][2], "c11_hulls": r[2][2],
            "orig_vol_cm3": round(r[1][3], 1), "c11_vol_cm3": round(r[2][3], 1),
            "orig_empty": round(1 - r[1][0].mean(), 3),
            "c11_empty": round(1 - r[2][0].mean(), 3)} for r in rows],
          open("/root/c11_cavity_profile.json", "w"), ensure_ascii=False, indent=1)
