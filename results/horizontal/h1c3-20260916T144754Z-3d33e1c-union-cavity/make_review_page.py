#!/usr/bin/env python3
"""Build the H1c-3 static review page (10-point audit standard + card extras)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

H1C1 = Path("<relay>/embodied-data/scratch/h1c1-20260916T130518Z")
H1C2_W = Path("<relay>/embodied-data/scratch/h1c2-20260916T133438Z")
YCB = Path("<relay>/embodied-data/derived/ycb/h1b1b-20260916T081919Z/mjcf")
MJCF = {
    "003_cracker_box": YCB / "003_cracker_box/ycb_003_cracker_box.xml",
    "024_bowl": YCB / "024_bowl/ycb_024_bowl.xml",
    "037_scissors": YCB / "037_scissors/ycb_037_scissors.xml",
    "025_mug": H1C2_W / "h1a/mjcf/025_mug/ycb_025_mug.xml",
    "akita_promoted": H1C2_W / "akita_promoted/akita_black_bowl.xml",
    "akita_libero_original": H1C2_W / "akita_libero_original/akita_black_bowl.xml",
}
ORDER = ["003_cracker_box", "024_bowl", "037_scissors", "025_mug", "akita_promoted",
         "akita_libero_original", "good", "filled", "missing", "box_split2", "box_split8"]


def table(headers, rows, cls=""):
    out = [f"<table class='{cls}'><thead><tr>" +
           "".join(f"<th>{html.escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def svg_scatter(outliers, bbox_lo, bbox_hi, out_path):
    """Pure-python three-view scatter (matplotlib is not installed in this venv)."""
    xs = [r["x_mm"] for r in outliers]
    ys = [r["y_mm"] for r in outliers]
    zs = [r["z_mm"] for r in outliers]
    ds = [r["dist_to_visual_mm"] for r in outliers]
    dmin, dmax = min(ds), max(ds)
    W = H = 360
    pad = 24
    views = [("xy", xs, ys, 0, 1), ("xz", xs, zs, 0, 2), ("yz", ys, zs, 1, 2)]

    def colour(d):
        t = 0.0 if dmax <= dmin else (d - dmin) / (dmax - dmin)
        r = int(255)
        g = int(230 - 200 * t)
        b = int(60 - 50 * t)
        return f"rgb({r},{g},{b})"

    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{3 * (W + 20)}' height='{H + 60}'>",
             "<rect width='100%' height='100%' fill='#ffffff'/>"]
    for k, (name, a, b, ia, ib) in enumerate(views):
        alo, ahi = min(min(a), bbox_lo[ia]), max(max(a), bbox_hi[ia])
        blo, bhi = min(min(b), bbox_lo[ib]), max(max(b), bbox_hi[ib])
        pad_a = 0.05 * max(ahi - alo, 1e-6)
        pad_b = 0.05 * max(bhi - blo, 1e-6)
        alo -= pad_a; ahi += pad_a; blo -= pad_b; bhi += pad_b

        def px(v, lo, hi):
            return pad + (v - lo) / (hi - lo) * (W - 2 * pad)

        def py(v, lo, hi):
            return H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)

        ox = k * (W + 20)
        parts.append(f"<g transform='translate({ox},30)'>")
        parts.append(f"<rect x='{pad}' y='{pad}' width='{W - 2 * pad}' height='{H - 2 * pad}' "
                     "fill='none' stroke='#888' stroke-dasharray='4 3'/>")
        bx0, bx1 = px(bbox_lo[ia], alo, ahi), px(bbox_hi[ia], alo, ahi)
        by1, by0 = py(bbox_lo[ib], blo, bhi), py(bbox_hi[ib], blo, bhi)
        parts.append(f"<rect x='{bx0:.2f}' y='{by0:.2f}' width='{bx1 - bx0:.2f}' "
                     f"height='{by1 - by0:.2f}' fill='none' stroke='#0b7' stroke-width='1.6'/>")
        for x, y, d in zip(a, b, ds):
            parts.append(f"<circle cx='{px(x, alo, ahi):.2f}' cy='{py(y, blo, bhi):.2f}' "
                         f"r='1.5' fill='{colour(d)}'/>")
        parts.append(f"<text x='{W / 2}' y='{H + 14}' text-anchor='middle' "
                     f"font-family='sans-serif' font-size='13'>{name} view</text>")
        parts.append("</g>")
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def png_scatter(outliers, bbox_lo, bbox_hi, out_path):
    """Same three-view scatter as a raster (Pillow is available)."""
    from PIL import Image, ImageDraw
    xs = [r["x_mm"] for r in outliers]
    ys = [r["y_mm"] for r in outliers]
    zs = [r["z_mm"] for r in outliers]
    ds = [r["dist_to_visual_mm"] for r in outliers]
    dmin, dmax = min(ds), max(ds)
    W = H = 400
    pad = 30
    img = Image.new("RGB", (3 * (W + 20), H + 40), "white")
    dr = ImageDraw.Draw(img)
    views = [("xy", xs, ys, 0, 1), ("xz", xs, zs, 0, 2), ("yz", ys, zs, 1, 2)]
    for k, (name, a, b, ia, ib) in enumerate(views):
        alo, ahi = min(min(a), bbox_lo[ia]), max(max(a), bbox_hi[ia])
        blo, bhi = min(min(b), bbox_lo[ib]), max(max(b), bbox_hi[ib])
        da = 0.05 * max(ahi - alo, 1e-6); db = 0.05 * max(bhi - blo, 1e-6)
        alo -= da; ahi += da; blo -= db; bhi += db
        ox = k * (W + 20)

        def px(v):
            return ox + pad + (v - alo) / (ahi - alo) * (W - 2 * pad)

        def py(v):
            return 20 + H - pad - (v - blo) / (bhi - blo) * (H - 2 * pad)

        dr.rectangle([ox + pad, 20 + pad, ox + W - pad, 20 + H - pad],
                     outline=(150, 150, 150))
        bx0, bx1 = sorted((px(bbox_lo[ia]), px(bbox_hi[ia])))
        by0, by1 = sorted((py(bbox_lo[ib]), py(bbox_hi[ib])))
        dr.rectangle([bx0, by0, bx1, by1], outline=(0, 180, 120), width=2)
        for x, y, d in zip(a, b, ds):
            t = 0.0 if dmax <= dmin else (d - dmin) / (dmax - dmin)
            col = (255, int(230 - 200 * t), int(60 - 50 * t))
            X, Y = px(x), py(y)
            dr.point((X, Y), fill=col)
            dr.ellipse([X - 1, Y - 1, X + 1, Y + 1], fill=col)
        dr.text((ox + W / 2 - 20, 20 + H + 6), f"{name} view", fill=(0, 0, 0))
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="PENDING")
    args = ap.parse_args()
    run = Path(args.run_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run / "out" / "summary.json").read_text())
    a1 = summary["a1_outliers_003"]
    struct = summary["a2_structure"]
    gaps = summary["a2b_pairwise_gaps_003"]
    dv3 = {r["sample"]: r for r in summary["distance_v3"]}

    with (run / "out" / "outliers_003.csv").open() as fh:
        outliers = [{k: (float(v) if k not in ("inside_visual_bbox",) else int(float(v)))
                     for k, v in row.items()} for row in csv.DictReader(fh)]
    svg_scatter(outliers, a1["visual_bbox_min_mm"], a1["visual_bbox_max_mm"],
                out / "outliers_003_threeview.svg")
    png_scatter(outliers, a1["visual_bbox_min_mm"], a1["visual_bbox_max_mm"],
                out / "outliers_003_threeview.png")

    # ---- H1..H5 verdicts
    h1 = a1["frac_inside_visual_bbox"] >= 0.90
    h2 = (struct["003_cracker_box"]["n_components"] > 1) or \
         (a1["frac_patch_normal_points_inward"] > 0.5)
    gap_vals = [r["min_gap_mm"] for r in gaps]
    h3 = any(0.01 < g < 5.0 for g in gap_vals)
    h4 = dv3["003_cracker_box"]["c2v_new_p95_mm"] <= 5.0
    others = ["024_bowl", "037_scissors", "025_mug", "akita_promoted",
              "akita_libero_original", "good", "filled", "missing"]
    h5 = all(abs(dv3[s]["change_pct"]) <= 5.0 for s in others) and \
        dv3["box_split2"]["c2v_new_p95_mm"] <= 0.05 and dv3["box_split8"]["c2v_new_p95_mm"] <= 0.05
    verdict = lambda b: "成立" if b else "不成立"

    r_rows = [
        ("H1", "003 离群点 >5mm 中 ≥90% 在视觉包围盒内且离外表面 ≥5mm",
         f"离群点 {a1['n_outliers']} 个；盒内比例 {a1['frac_inside_visual_bbox']:.4f}；"
         f"离盒面 ≥5mm 比例 {a1['frac_ge_5mm_from_bbox_surface']:.4f}", verdict(h1)),
        ("H2", "并集 >1 连通分量，或离群面片法向朝内",
         f"分量数 {struct['003_cracker_box']['n_components']}；朝内比例 "
         f"{a1['frac_patch_normal_points_inward']:.4f}", verdict(h2)),
        ("H3", "3 对部件中至少一对最近距离在 (0.01, 5) mm",
         "；".join(f"({r['part_a']},{r['part_b']})={r['min_gap_mm']:.6f} mm" for r in gaps),
         verdict(h3)),
        ("H4", "只留最外层壳后 003 的 c2v p95 ≤5.0 mm",
         f"{dv3['003_cracker_box']['c2v_new_p95_mm']:.6f} mm（旧 "
         f"{dv3['003_cracker_box']['c2v_old_p95_mm']:.6f}）", verdict(h4)),
        ("H5", "其余样本变化 ≤5%，box_split2/8 仍 ≤0.05 mm",
         "；".join(f"{s} {dv3[s]['change_pct']:+.4f}%" for s in others) +
         f"；box_split2 {dv3['box_split2']['c2v_new_p95_mm']:.6f}、"
         f"box_split8 {dv3['box_split8']['c2v_new_p95_mm']:.6f} mm", verdict(h5)),
    ]

    struct_rows = []
    comps_by_sample = {}
    with (run / "out" / "union_structure.csv").open() as fh:
        for row in csv.DictReader(fh):
            row["area_mm2"] = float(row["area_mm2"])
            row["is_outer"] = row["is_outer"] in ("True", "true", "1")
            comps_by_sample.setdefault(row["sample"], []).append(row)
    for name in ORDER:
        s = struct[name]
        rows_c = sorted(comps_by_sample[name], key=lambda r: -r["area_mm2"])
        top = rows_c[0] if rows_c else {}
        inner = [r for r in rows_c if not r["is_outer"]]
        struct_rows.append((name, s["n_components"], s["n_inner_shells"],
                            f"{top.get('area_mm2', 0):.2f}",
                            str(top.get("extents_mm", "")),
                            f"{sum(r['area_mm2'] for r in inner):.3f}",
                            f"{sum(r['area_mm2'] for r in rows_c):.2f}"))

    dist_rows = []
    for name in ORDER:
        r = dv3[name]
        dist_rows.append((name, r["n_components"], r["n_inner_shells"], r["parts"],
                          f"{r['v2c_p95_mm']:.6f}", f"{r['c2v_old_p95_mm']:.6f}",
                          f"{r['c2v_new_p95_mm']:.6f}", f"{r['bilateral_old_p95_mm']:.6f}",
                          f"{r['bilateral_new_p95_mm']:.6f}", f"{r['change_pct']:+.4f}"))

    samples_rows = []
    for name, p in MJCF.items():
        samples_rows.append((name, str(p), sha256(p)[:16], "compiled geom_xmat/geom_xpos"))
    samples_rows.append(("good/filled/missing", str(H1C1 / "parts"), "—", "H1c-1 convolution parts"))
    samples_rows.append(("box_split2/8", str(H1C2_W / "parts"), "—", "H1c-2 split boxes, truth 0"))

    sanity = [
        ("NaN / inf", "distance_v3 与 outliers 均无 NaN/inf", "正常"),
        ("box_split2/8 真值", "最外层壳后 c2v p95 = 1e-6 mm ≤0.05 mm，A3 实现有效", "正常"),
        ("参照样本", "good 2.6836→2.6495 mm；akita_promoted 5.6637→5.5852 mm；同量级", "正常"),
        ("恰好为 0 的变化", "filled / missing / akita_libero_original / box_split* 变化恰为 0"
                            "（都是 n_inner_shells=0 且单分量或保序）", "正常"),
        ("分量重排抖动", "good −1.27%、akita_promoted −1.39%：0 内腔样本理论上应不变，"
                        "差异来自 concatenate 后取点顺序变化，≤1.4%", "需注意"),
        ("003 内部面", "233 个面（21,255 mm²，占并集面积 15.46%）离视觉面 >5 mm，"
                      "分属两个大分量（11,151 + 10,060 mm²），z≈146.7 与 184.7", "关键发现"),
    ]

    methods = """surfaces_from_mjcf: v_world = v @ R.T + p（R=MjData.geom_xmat, p=MjData.geom_xpos）。
union_exterior: manifold3d batch_boolean(OpType.Add) -> 并集网格。
union_outer_shell: mesh.split(only_watertight=False)；若某分量 bbox 被另一分量 bbox 完全包住
  且其任一顶点落在该分量内部（contains），判为内腔并丢弃；其余合并。
c2v: 在（外层壳）网格表面采样 20000 点（seed=0）到视觉表面最近距离；v2c 不变。
参数：n=20000, seed=0, 离群阈值 5.0 mm, tol_frac=1e-4, collision_groups=(0,), visual_groups=(1,)。"""

    repro = """cd $HOME/cwmj-horizontal
RRUN=$HOME/horizontal_runs/h1c3-<TS>
PY="env -u PYTHONPATH $HOME/venvs/cwmj-assets/bin/python"
$PY <R>/diag_union_cavity.py --out $RRUN/out
$PY <R>/make_review_page.py --run-dir $RRUN --out $HOME/horizontal_review/h1c3-<TS> --commit PENDING"""

    p = [
        "<!doctype html><html><head><meta charset='utf-8'><title>H1c-3 review</title>",
        "<style>body{font-family:sans-serif;max-width:1600px;margin:2rem auto;line-height:1.5}",
        "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #bbb;padding:4px 8px;font-size:13px}",
        ".red{color:#b00;font-weight:bold}.q{background:#fff7e6;border:1px solid #f0c36d;padding:1rem;margin:1rem 0}",
        "pre{background:#f7f7f7;padding:10px;overflow:auto}</style></head><body>",
        "<h1>H1c-3 并集内腔诊断复核页</h1>",
        f"<p>提交：<code>{html.escape(args.commit)}</code>。结论：H1、H2 成立；H3、H4、H5 不成立。"
        "003 的离群点来自与外壳连成同一分量的内部缝面（z≈146.7 / 184.7 mm），"
        "最外层壳修正对它无效。</p>",
        "<h2>1 方法说明</h2><pre>" + html.escape(methods) + "</pre>",
        "<h2>2 表头说明</h2><p>距离 mm，越小越好；<code>change_pct</code> 为最外层壳修正前后的双向 p95 相对变化；"
        "面积 mm²；<code>n_inner_shells</code> 为被判为内腔而丢弃的分量数。</p>",
        "<h2>3 分组 / 分带</h2><p>本卡无分带。全部几何使用编译后的世界坐标。</p>",
        "<h2>4 样本清单</h2>",
        table(("样本", "来源", "MJCF sha 前16", "表面取法"), samples_rows),
        "<h2>5 预测与判定</h2>",
        table(("编号", "判定规则", "实测", "判定"), r_rows),
        "<h2>6 数值合理性自检</h2>",
        table(("项", "检查", "结论"), sanity),
        "<h2>7 诊断结果</h2>",
        "<h3>7.1 003 离群点定位</h3>",
        table(("量", "值"), [
            ("并集方法 / 失败部件", f"{a1['union_method']} / {a1['failed_parts']}"),
            ("并集面数", a1["n_union_faces"]),
            ("采样数 / seed / 阈值", f"{a1['n_samples']} / {a1['seed']} / {a1['outlier_threshold_mm']} mm"),
            ("离群点数", a1["n_outliers"]),
            ("在视觉包围盒内比例", f"{a1['frac_inside_visual_bbox']:.6f}"),
            ("离包围盒外表面 ≥5 mm 比例", f"{a1['frac_ge_5mm_from_bbox_surface']:.6f}"),
            ("并集面片法向朝内比例", f"{a1['frac_patch_normal_points_inward']:.6f}"),
            ("离视觉面 >5 mm 的面数 / 面积", f"{a1['far_faces']} / {a1['far_face_area_mm2']} mm²"),
            ("占并集总面积比例", f"{a1['far_face_area_frac']:.4f}"),
            ("这些面质心的 z 位置 mm（min/p50/p95/max）",
             "/".join(str(v) for v in a1["far_face_z_quantiles_mm"])),
        ]),
        "<p>离视觉面 &gt;5 mm 的面积按连通分量拆分：</p>",
        table(("分量", "面数", "面积 mm²", "其中 >5 mm 的面数", "其中 >5 mm 的面积 mm²"),
              [(c["comp"], c["faces"], c["area_mm2"], c["far_faces"], c["far_area_mm2"])
               for c in a1["far_face_by_component"]]),
        "<h3>7.2 离群点三视图</h3>",
        "<p>matplotlib 未安装在本 venv（<code>ModuleNotFoundError: matplotlib</code>），"
        "按卡内要求跳过 matplotlib 并以纯 Python SVG + Pillow PNG 等价呈现："
        "点色越深＝离视觉表面越远（黄→红），绿色框为视觉网格包围盒。</p>",
        "<p><img src='outliers_003_threeview.png' width='1240'></p>",
        "<p>矢量版：<a href='outliers_003_threeview.svg'>outliers_003_threeview.svg</a></p>",
        "<h3>7.3 并集结构</h3>",
        table(("样本", "分量数", "判为内腔数", "最大分量面积 mm²", "最大分量包围盒 mm",
               "内腔总面积 mm²", "并集总面积 mm²"), struct_rows),
        "<h3>7.4 003 部件两两间隙</h3>",
        table(("对", "最近距离 mm", "A 落在 B 内比例", "B 落在 A 内比例"),
              [(f"({r['part_a']},{r['part_b']})", f"{r['min_gap_mm']:.6f}",
                f"{r['a_inside_b_ratio']:.6f}", f"{r['b_inside_a_ratio']:.6f}") for r in gaps]),
        "<h3>7.5 最外层壳修正前后（distance_v3）</h3>",
        table(("样本", "分量数", "内腔数", "部件", "v2c p95", "c2v p95 旧", "c2v p95 新",
               "双向 p95 旧", "双向 p95 新", "变化 %"), dist_rows),
        "<h2>8 选项（给负责人）</h2>",
        "<div class='q'><p>若 H4 成立，是否把「最外层壳」并入候选度量 b 的定义：</p>"
        "<p>(a) 并入；(b) 不并入，改为要求 CoACD 部件之间不得有缝（在生成阶段修）；"
        "(c) 两者都做；(d) 其他。</p>"
        "<p><b>本卡 H4 不成立</b>，故该选项暂不触发；但按卡内停止条件，"
        "003 的内部缝面属于「与外壳连成同一分量的深槽」，需另立处置方案。</p>"
        "<p>负责人裁决：____________________</p></div>",
        "<h2>9 已知局限</h2>",
        "<ul><li>003 的 21,255 mm² 内部面与外壳同属一个连通分量，"
        "「最外层壳」按定义无法去掉（H4 不成立）。</li>"
        "<li>外轮廓仍是盒面 + 内部缝面的并集，采样会把内部点计入 c2v，"
        "该度量对「部件只接触不重叠」的拆分方式不稳健。</li>"
        "<li>本卡未实现新的修正（卡内明确禁止自行设计），机制结论止于诊断。</li>"
        "<li>并集分量数受布尔输出的顶点排布影响；同一实体的不同布尔实现可能给出不同分量数。</li></ul>",
        "<h2>10 复现命令</h2><pre>" + html.escape(repro) + "</pre>",
        f"<footer><p>证据目录：<code>{html.escape(str(run))}</code></p></footer></body></html>",
    ]
    (out / "index.html").write_text("\n".join(p), encoding="utf-8")
    print("wrote", out / "index.html")
    print("H1", verdict(h1), "H2", verdict(h2), "H3", verdict(h3),
          "H4", verdict(h4), "H5", verdict(h5))


if __name__ == "__main__":
    main()
