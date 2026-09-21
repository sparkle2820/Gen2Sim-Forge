# -*- coding: utf-8 -*-
"""C8 修正版：用纹理栈给**原件几何**上色，得到「原几何 + 生成贴图」且 UV 自洽。

第一版直接把生成贴图贴到原件的原 UV 上，结果是彻底乱贴
（渲染图上出现原件没有的蓝色块与碎裂色块）——Hunyuan3D 自己做 UV 展开，
两套 UV 不兼容。那样测到的是「乱贴的破坏力」，不是「生成贴图的保真度」。

正确做法：把原件 obj 交给纹理栈，让它自己展 UV 再上色。
产出的 obj 带自己的 UV 与贴图，几何仍是原件的——这才是干净的视觉域单变量。
"""
import glob, json, os, sys, time, traceback

REPO = "/root/hy3d_src/repo"
sys.path.insert(0, os.path.join(REPO, "hy3dshape"))
sys.path.insert(0, os.path.join(REPO, "hy3dpaint"))
sys.path.insert(0, "/root")

OUT = "/root/m1_painted_orig"


def main():
    os.makedirs(OUT, exist_ok=True)
    from libero_swap import CATS, object_dir, BACKUP
    import xml.etree.ElementTree as ET
    ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"

    jobs = []
    for name in CATS:
        d = os.path.join(BACKUP, os.path.relpath(object_dir(name), ASSETS))
        objs = [p for p in glob.glob(os.path.join(d, "*.obj"))
                if not os.path.basename(p).endswith("_col.obj")]
        img = f"/root/gen_inputs_v3/{name}/{name}_az035.png"
        if not objs or not os.path.exists(img):
            print(f"{name}: 缺 obj 或输入图，跳过"); continue
        objs.sort(key=lambda p: -os.path.getsize(p))
        if os.path.exists(os.path.join(OUT, name, f"{name}_textured.obj")):
            continue
        jobs.append((name, objs[0], img))
    print(f"待上色 {len(jobs)} 件（原件几何）", flush=True)
    if not jobs:
        return 0

    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    conf = Hunyuan3DPaintConfig(6, 512)
    conf.realesrgan_ckpt_path = os.path.join(REPO, "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = os.path.join(REPO, "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = os.path.join(REPO, "hy3dpaint/hunyuanpaintpbr")
    conf.multiview_pretrained_path = "tencent/Hunyuan3D-2.1"
    t = time.perf_counter()
    pipe = Hunyuan3DPaintPipeline(conf)
    print(f"权重加载 {time.perf_counter()-t:.1f} s", flush=True)

    rec = []
    for i, (name, obj, img) in enumerate(jobs, 1):
        d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
        t = time.perf_counter()
        try:
            pipe(mesh_path=obj, image_path=img,
                 output_mesh_path=os.path.join(d, f"{name}_textured.obj"),
                 save_glb=False)
            dt = time.perf_counter() - t
            ok = os.path.exists(os.path.join(d, f"{name}_textured.obj"))
            print(f"[{i}/{len(jobs)}] {name:20s} {dt:6.1f} s 产物={'有' if ok else '无'}",
                  flush=True)
            rec.append(dict(obj=name, seconds=round(dt, 1), ok=ok))
        except Exception:
            print(f"[{i}/{len(jobs)}] {name:20s} 失败", flush=True)
            traceback.print_exc(limit=2)
            rec.append(dict(obj=name, ok=False))
        json.dump(rec, open("/root/c8_paint_ledger.json", "w"),
                  indent=1, ensure_ascii=False)
    good = [r for r in rec if r["ok"]]
    print(f"\n成功 {len(good)}/{len(rec)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
