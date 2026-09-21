# -*- coding: utf-8 -*-
"""M1.2 纹理阶段：一次加载权重，连续给多件上色。

M0 的烟测每次都重新实例化管线（16.5 s 加载 + 50.4 s 上色）。批量时权重只需加载一次，
所以真实的边际成本是 50 s/件而不是 67 s/件——这个差别在 216 件上是 1 小时。

每件取 seed42（三个 seed 里的第一个），先凑出「每件一个完整贴图资产」的一套，
这套齐了就能做第一次 18 件全量替换的端到端评测。
"""
import glob, json, os, sys, time, traceback

REPO = "/root/hy3d_src/repo"
sys.path.insert(0, os.path.join(REPO, "hy3dshape"))
sys.path.insert(0, os.path.join(REPO, "hy3dpaint"))

OUT = "/root/m1_painted"
SEED = 42


def main():
    os.makedirs(OUT, exist_ok=True)
    objs = sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob("/root/m1_slice/*/"))
    objs = [o for o in objs if os.path.exists(
        f"/root/m1_slice/{o}/{o}_seed{SEED}.glb")]
    todo = [o for o in objs
            if not os.path.exists(os.path.join(OUT, o, f"{o}_textured.obj"))]
    print(f"{len(objs)} 件有 seed{SEED} 网格，待上色 {len(todo)} 件", flush=True)
    if not todo:
        return 0

    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    conf = Hunyuan3DPaintConfig(6, 512)
    conf.realesrgan_ckpt_path = os.path.join(REPO, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = os.path.join(REPO, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = os.path.join(REPO, "hy3dpaint/hunyuanpaintpbr")
    conf.multiview_pretrained_path = "tencent/Hunyuan3D-2.1"

    t = time.perf_counter()
    pipe = Hunyuan3DPaintPipeline(conf)
    load_s = time.perf_counter() - t
    print(f"权重加载 {load_s:.1f} s（只加载一次，之后每件的边际成本才是真实吞吐）",
          flush=True)

    rec = []
    for i, o in enumerate(todo, 1):
        mesh = f"/root/m1_slice/{o}/{o}_seed{SEED}.glb"
        img = f"/root/gen_inputs_v3/{o}/{o}_az035.png"
        if not os.path.exists(img):
            print(f"[{i}/{len(todo)}] {o}: 缺输入图，跳过"); continue
        d = os.path.join(OUT, o); os.makedirs(d, exist_ok=True)
        t = time.perf_counter()
        try:
            pipe(mesh_path=mesh, image_path=img,
                 output_mesh_path=os.path.join(d, f"{o}_textured.obj"),
                 save_glb=False)
            dt = time.perf_counter() - t
            ok = os.path.exists(os.path.join(d, f"{o}_textured.obj"))
            print(f"[{i}/{len(todo)}] {o:20s} {dt:6.1f} s  产物={'有' if ok else '无'}",
                  flush=True)
            rec.append(dict(obj=o, seconds=round(dt, 1), ok=ok))
        except Exception:
            dt = time.perf_counter() - t
            print(f"[{i}/{len(todo)}] {o:20s} {dt:6.1f} s  失败", flush=True)
            traceback.print_exc(limit=3)
            rec.append(dict(obj=o, seconds=round(dt, 1), ok=False,
                            error=traceback.format_exc(limit=1)[:200]))
        json.dump(dict(load_seconds=round(load_s, 1), items=rec),
                  open("/root/m1_paint_ledger.json", "w"), indent=1, ensure_ascii=False)

    good = [r for r in rec if r["ok"]]
    if good:
        import statistics as st
        print(f"\n成功 {len(good)}/{len(rec)}  "
              f"上色耗时 中位 {st.median(r['seconds'] for r in good):.1f} s/件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
