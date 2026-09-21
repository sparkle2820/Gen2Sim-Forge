# libero_10 的 18 件对象各自的网格文件在哪、什么格式。
# 管线要替换的正是这些文件，先确认每一件都定位得到，避免到 S3 才发现缺口。
import os, glob
CATS = """akita_black_bowl alphabet_soup basket black_book butter chefmate_8_frypan
chocolate_pudding cream_cheese ketchup milk moka_pot orange_juice plate
porcelain_mug red_coffee_mug tomato_sauce white_yellow_mug wine_bottle""".split()
ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
for c in CATS:
    hits = glob.glob(os.path.join(ASSETS, "**", c), recursive=True)
    hits = [h for h in hits if os.path.isdir(h)]
    if not hits:
        print(f"{c:28s} 未找到目录")
        continue
    d = hits[0]
    rel = os.path.relpath(d, ASSETS)
    meshes = glob.glob(os.path.join(d, "**", "*.obj"), recursive=True) + \
             glob.glob(os.path.join(d, "**", "*.stl"), recursive=True)
    mtl = glob.glob(os.path.join(d, "**", "*.mtl"), recursive=True)
    print(f"{c:28s} {rel:45s} obj/stl={len(meshes):3d} mtl={len(mtl)}")
