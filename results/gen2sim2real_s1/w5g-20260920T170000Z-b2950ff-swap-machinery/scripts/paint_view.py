# -*- coding: utf-8 -*-
"""给指定对象上色，输入图视角可选（§52 / 待办 1d：az035 挡住了杯把）。

与 paint_batch.py 同配置（Hunyuan3D-2.1 paint，6 视图 512），只把输入图与产物目录参数化，
不覆盖 M1 的 /root/m1_painted。用法：
  python paint_view.py --objs red_coffee_mug,white_yellow_mug --view 125 \
      --slice /root/m1_az125_slice --out /root/m1_az125_painted
"""
import argparse, json, os, sys, time, traceback

REPO = "/root/hy3d_src/repo"
sys.path.insert(0, os.path.join(REPO, "hy3dshape"))
sys.path.insert(0, os.path.join(REPO, "hy3dpaint"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objs", required=True)
    ap.add_argument("--view", default="035")
    ap.add_argument("--slice", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    conf = Hunyuan3DPaintConfig(6, 512)
    conf.realesrgan_ckpt_path = os.path.join(REPO, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = os.path.join(REPO, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = os.path.join(REPO, "hy3dpaint/hunyuanpaintpbr")
    conf.multiview_pretrained_path = "tencent/Hunyuan3D-2.1"
    pipe = Hunyuan3DPaintPipeline(conf)
    rec = []
    for o in a.objs.split(","):
        mesh = f"{a.slice}/{o}/{o}_seed{a.seed}.glb"
        img = f"/root/gen_inputs_v3/{o}/{o}_az{a.view}.png"
        d = os.path.join(a.out, o); os.makedirs(d, exist_ok=True)
        t = time.perf_counter()
        try:
            pipe(mesh_path=mesh, image_path=img,
                 output_mesh_path=os.path.join(d, f"{o}_textured.obj"), save_glb=False)
            ok = os.path.exists(os.path.join(d, f"{o}_textured.obj"))
        except Exception:
            traceback.print_exc(limit=3); ok = False
        dt = time.perf_counter() - t
        print(f"{o:20s} az{a.view}  {dt:6.1f} s  产物={'有' if ok else '无'}", flush=True)
        rec.append(dict(obj=o, view=a.view, seconds=round(dt, 1), ok=ok))
    json.dump(rec, open(os.path.join(a.out, "paint_ledger.json"), "w"), indent=1)
    return 0 if all(r["ok"] for r in rec) else 1


if __name__ == "__main__":
    sys.exit(main())
