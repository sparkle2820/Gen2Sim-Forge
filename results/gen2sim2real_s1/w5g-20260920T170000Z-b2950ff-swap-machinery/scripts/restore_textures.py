# -*- coding: utf-8 -*-
"""从主备份复原贴图。

libero_swap.restore 只管 XML 与 visual/*.msh，不管贴图；
而我为 C6 建的 swap_backup_c6 用「对象名__贴图名」做文件名，
black_book_texture.png / white_yellow_mug_texture.png 这类名字里本身含下划线，
${b%%__*} 在部分文件上切错了对象名。

直接从 /root/libero_asset_backup 按相对路径复原，不绕中间备份——
主备份是逐文件镜像，路径天然唯一，没有拆名歧义。
"""
import glob, os, shutil, sys
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
n = bad = 0
for name in CATS:
    d = object_dir(name)
    b = os.path.join(BACKUP, os.path.relpath(d, ASSETS))
    for pat in ("*.png", "*.jpg", "*.jpeg"):
        for src in glob.glob(os.path.join(b, pat)):
            dst = os.path.join(d, os.path.basename(src))
            n += 1
            if not os.path.exists(dst) or \
               open(src, "rb").read() != open(dst, "rb").read():
                shutil.copy2(src, dst); bad += 1
print(f"检查 {n} 个贴图，复原 {bad} 个")

# 复核
left = 0
for name in CATS:
    d = object_dir(name)
    b = os.path.join(BACKUP, os.path.relpath(d, ASSETS))
    for pat in ("*.xml", "visual/*.msh", "*.png", "*.jpg"):
        for src in glob.glob(os.path.join(b, pat)):
            dst = os.path.join(d, os.path.relpath(src, b))
            if not os.path.exists(dst) or \
               open(src, "rb").read() != open(dst, "rb").read():
                print("  仍不一致:", os.path.relpath(dst, ASSETS)); left += 1
print(f"复核：仍不一致 {left}")
