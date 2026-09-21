# -*- coding: utf-8 -*-
"""把生成资产换进 LIBERO 的唯一入口。

要点（均为 2026-09-20 在盘上实测，不是约定）：
  * MJCF 引用的是 visual/*_vis.msh，不是 .obj —— 只改 .obj 无效。
  * scale 写死在 XML 里，且同一个 msh 可能被多个 XML 以不同 scale 引用
    （wine_bottle_red_main: 0.5 与 0.7）。所以尺度绝不烘焙进 msh，
    新几何一律归一到「原 msh 的原始单位包围盒」。
  * 碰撞体有两套方案：手工 type="box" 图元（milk 4 个 / wine_bottle 22 个，
    目录里的 *_col.obj 没被引用）与 collision/*_ch.stl 真网格。D17 裁决统一
    改写为 CoACD 凸包 mesh geom。
  * body 下的 bottom_site / top_site / horizontal_radius_site 与尺寸绑定，
    LIBERO 用它们放置物体；换几何后必须同步，否则物体悬空或陷台面。

模式：
  identity-msh  原 msh 读出原样写回，XML 不动。只验 msh 写出器。
  restore       从备份恢复。
"""
import argparse, glob, os, re, shutil, sys, xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msh_io import read_msh, write_msh

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
BACKUP = "/root/libero_asset_backup"

CATS = """akita_black_bowl alphabet_soup basket black_book butter chefmate_8_frypan
chocolate_pudding cream_cheese ketchup milk moka_pot orange_juice plate
porcelain_mug red_coffee_mug tomato_sauce white_yellow_mug wine_bottle""".split()


def object_dir(name):
    hits = [d for d in glob.glob(os.path.join(ASSETS, "**", name), recursive=True)
            if os.path.isdir(d)]
    if not hits:
        raise FileNotFoundError(f"找不到对象目录: {name}")
    return hits[0]


def scan(name):
    """返回该对象的全部 (xml, mesh_name, msh 相对路径, scale) 引用。

    一对多是常态，不是异常：同一个 msh 被多个 XML 引用时必须全部枚举，
    否则改一处、漏一处。
    """
    d = object_dir(name)
    refs = []
    for xml in sorted(glob.glob(os.path.join(d, "*.xml"))):
        txt = open(xml, encoding="utf-8").read()
        for m in re.finditer(r'<mesh file="([^"]+\.msh)"\s+name="([^"]+)"\s+scale="([^"]+)"', txt):
            rel, mname, sc = m.groups()
            refs.append(dict(xml=xml, mesh=mname, rel=rel, scale=sc,
                             path=os.path.join(d, rel)))
    return refs


def backup_once():
    if os.path.exists(BACKUP):
        return False
    shutil.copytree(ASSETS, BACKUP, symlinks=True)
    return True


def restore(full=False):
    """把资产回滚到备份状态。

    默认增量：只看本工具会改的文件（对象目录下的 *.xml 与 visual/*.msh），
    先按 size+mtime 粗筛再按内容确认，并清掉本工具新增的 collision_coacd/ 目录。
    全树比对留给 --full：一次约 70 分钟，只在怀疑状态不一致时用。
    """
    import shutil as _sh
    if not os.path.exists(BACKUP):
        sys.exit("没有备份可恢复")

    if full:
        n = 0
        for root, _, files in os.walk(BACKUP):
            for f in files:
                src = os.path.join(root, f)
                dst = os.path.join(ASSETS, os.path.relpath(src, BACKUP))
                if (not os.path.exists(dst)
                        or open(src, "rb").read() != open(dst, "rb").read()):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    _sh.copy2(src, dst); n += 1
        print(f"全树回滚完成，替换 {n} 个文件")
        return

    restored = removed = 0
    for name in CATS:
        try:
            d = object_dir(name)
        except FileNotFoundError:
            continue
        rel_dir = os.path.relpath(d, ASSETS)
        bdir = os.path.join(BACKUP, rel_dir)
        # 1) 回滚 XML、visual/*.msh 与贴图
        #    贴图是 C6（第一次替换贴图的轮次）暴露出来的缺口：
        #    此前只回滚前两类，跑完 restore 后 18 件贴图仍是生成版。
        for pat in ("*.xml", os.path.join("visual", "*.msh"),
                    "*.png", "*.jpg", "*.jpeg"):
            for src in glob.glob(os.path.join(bdir, pat)):
                dst = os.path.join(d, os.path.relpath(src, bdir))
                if not os.path.exists(dst):
                    _sh.copy2(src, dst); restored += 1; continue
                a, b = os.stat(src), os.stat(dst)
                if a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 1e-6:
                    continue
                if open(src, "rb").read() != open(dst, "rb").read():
                    _sh.copy2(src, dst); restored += 1
        # 2) 清掉本工具新增的目录
        coacd = os.path.join(d, "collision_coacd")
        if os.path.isdir(coacd) and not os.path.isdir(os.path.join(bdir, "collision_coacd")):
            _sh.rmtree(coacd); removed += 1
    print(f"增量回滚完成：替换 {restored} 个文件，清理 {removed} 个 collision_coacd 目录")


def identity_msh(names):
    """C0 对照：读出再原样写回。跑完 eval 必须复现基线，否则写出器有问题。"""
    n = 0
    for name in names:
        for r in scan(name):
            if not os.path.exists(r["path"]):
                print(f"  跳过（文件不存在）{r['rel']}")
                continue
            before = open(r["path"], "rb").read()
            m = read_msh(r["path"])
            write_msh(r["path"], m["vert"], m["norm"], m["uv"], m["face"])
            after = open(r["path"], "rb").read()
            flag = "字节相同" if before == after else "!! 字节不同"
            print(f"  {name:22s} {r['rel']:38s} {flag}")
            n += 1
    print(f"共处理 {n} 个 msh")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["identity-msh", "scan", "restore"])
    ap.add_argument("--objects", default="all")
    ap.add_argument("--full", action="store_true",
                    help="全树比对回滚（约 70 分钟），只在怀疑状态不一致时用")
    a = ap.parse_args()

    if a.mode == "restore":
        restore(full=a.full); return

    names = CATS if a.objects == "all" else a.objects.split(",")

    if a.mode == "scan":
        for name in names:
            for r in scan(name):
                print(f"{name:22s} {os.path.basename(r['xml']):32s} "
                      f"{r['rel']:38s} scale={r['scale']}")
        return

    made = backup_once()
    print(f"备份 {BACKUP}：{'新建' if made else '已存在，沿用'}")
    identity_msh(names)


if __name__ == "__main__":
    main()
