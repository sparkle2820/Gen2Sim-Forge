# -*- coding: utf-8 -*-
"""静置稳定性：物体自由落到平面上，落定后倾了多少。

来由：C1b 失败局的第 0 帧里 tomato sauce 与 chocolate pudding 已经倒了，
说明崩塌发生在操作开始之前。原碰撞体是手工平底盒子，CoACD 凸包忠实保留了
罐底微凸，于是物体自己翻倒。外扩量与支撑高度都解释不了，这个能。

判据：落定后 body z 轴与世界 z 轴的夹角。原资产应当接近 0。
"""
import glob, os, sys
import numpy as np, mujoco
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"

WRAP = """<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/>
    <body name="probe" pos="0 0 %(z)f">
      <freejoint/>
      <include file="%(inc)s"/>
    </body>
  </worldbody>
</mujoco>"""


def tilt_after_settle(xml, seconds=2.0):
    """把对象 XML 的 body 内容搬进一个带地面的世界，落定后量倾角。"""
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml); root = tree.getroot()
    # 复制 asset 段并把相对路径绝对化
    d = os.path.dirname(os.path.abspath(xml))
    m = ET.Element("mujoco")
    comp = ET.SubElement(m, "compiler", {"meshdir": d, "texturedir": d,
                                         "inertiagrouprange": "0 0"})
    a = root.find("asset")
    if a is not None:
        m.append(a)
    wb = ET.SubElement(m, "worldbody")
    ET.SubElement(wb, "geom", {"type": "plane", "size": "2 2 0.1", "pos": "0 0 0"})
    body = ET.SubElement(wb, "body", {"name": "probe", "pos": "0 0 0.25"})
    ET.SubElement(body, "freejoint")
    src = None
    for b in root.iter("body"):
        if b.findall("geom"):
            src = b; break
    if src is None:
        return None
    for g in src.findall("geom"):
        body.append(g)
    s = ET.tostring(m, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(s)
    data = mujoco.MjData(model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    q = data.qpos[3:7]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


print(f"{'对象':22s} {'原倾角°':>9s} {'新倾角°':>9s}  判定")
for name in CATS:
    for xml in sorted(glob.glob(os.path.join(object_dir(name), "*.xml"))):
        if os.path.basename(xml) != name + ".xml":
            continue
        rel = os.path.relpath(xml, ASSETS)
        try:
            a = tilt_after_settle(os.path.join(BACKUP, rel))
            b = tilt_after_settle(xml)
        except Exception as e:
            print(f"{name:22s} 跳过: {str(e)[:70]}"); continue
        if a is None or b is None: continue
        bad = "倒了" if b - a > 20 else ("偏" if b - a > 5 else "")
        print(f"{name:22s} {a:9.1f} {b:9.1f}  {bad}")
