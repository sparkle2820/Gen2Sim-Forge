# -*- coding: utf-8 -*-
"""用落定门禁逐件验收当前碰撞体，并与原碰撞体对照。

这是门禁在工厂里的用法：按件判。场景级落定是集成测试，按件判才能定位到资产、
才能触发横向协议的「阶梯全 FAIL」分流分支。
"""
import glob, json, os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco
import xml.etree.ElementTree as ET
sys.path.insert(0, "/root")
from libero_swap import CATS, object_dir, BACKUP
import settle_gate as SG

ASSETS = "/root/openvla-oft/LIBERO/libero/libero/assets"
DROP_H = 0.05
TILT0 = 3.0      # 初始 3 度倾斜：完全水平放置会让不稳的支撑面恰好平衡，漏判


def build_probe(xml):
    """把对象 XML 的 body 搬进一个带地面的世界，投放高度 5 cm、初始倾斜 3 度。"""
    tree = ET.parse(xml); root = tree.getroot()
    d = os.path.dirname(os.path.abspath(xml))
    m = ET.Element("mujoco")
    ET.SubElement(m, "compiler", {"meshdir": d, "texturedir": d,
                                  "inertiagrouprange": "0 0"})
    ET.SubElement(m, "option", {"timestep": "0.002"})
    a = root.find("asset")
    if a is not None:
        m.append(a)
    wb = ET.SubElement(m, "worldbody")
    # 地面用 box 而非 plane：LIBERO 的桌子是 box，二者的接触处理不同，
    # 实测会把判定翻过来（butter 0.3->59.9 deg/s，wine_bottle 倾角 90->0 度）。
    ET.SubElement(wb, "geom", {"type": "box", "size": "1 1 0.2", "pos": "0 0 -0.2",
                               "friction": "0.95 0.3 0.1"})
    th = np.radians(TILT0)
    body = ET.SubElement(wb, "body", {"name": "probe", "pos": f"0 0 {DROP_H}",
                                      "quat": f"{np.cos(th/2)} {np.sin(th/2)} 0 0"})
    ET.SubElement(body, "freejoint")
    src = None
    for b in root.iter("body"):
        if b.findall("geom"):
            src = b; break
    if src is None:
        return None
    for g in src.findall("geom"):
        body.append(g)
    return ET.tostring(m, encoding="unicode")


def run(xml):
    s = build_probe(xml)
    if s is None:
        return None
    model = mujoco.MjModel.from_xml_string(s)
    data = mujoco.MjData(model)
    return SG.measure(model, data, lambda: mujoco.mj_step(model, data),
                      max_steps=1500)


out = {}
hdr = f"{'对象':22s} {'凸包':>4s} | {'新 线速度':>9s} {'角速度':>8s} {'漂移':>7s} {'倾角':>6s} {'判':>10s} | {'原 判':>6s}"
print(hdr); print("-" * len(hdr))
for name in CATS:
    xml = os.path.join(object_dir(name), name + ".xml")
    old = os.path.join(BACKUP, os.path.relpath(xml, ASSETS))
    if not os.path.exists(xml):
        continue
    try:
        rn = run(xml); ro = run(old)
    except Exception as e:
        print(f"{name:22s} 失败: {str(e)[:60]}"); continue
    if rn is None or ro is None:
        continue
    mn = mujoco.MjModel.from_xml_path(xml)
    nh = int((mn.geom_group == 0).sum())
    verdict = "过" if rn.settled_loose else "**拒收**"
    ov = "过" if ro.settled_loose else "拒收"
    print(f"{name:22s} {nh:4d} | {rn.linear_mps:9.4f} {rn.angular_dps:8.1f} "
          f"{rn.drift_mm:7.1f} {rn.tilt_deg:6.1f} {verdict:>10s} | {ov:>6s}")
    out[name] = {"new": rn.as_dict(), "old": ro.as_dict(), "hulls": nh}

json.dump(out, open("/root/settle_gate_report_box.json", "w"), indent=1, ensure_ascii=False)
n_rej = sum(1 for v in out.values() if not v["new"]["settled_loose"])
n_rej_old = sum(1 for v in out.values() if not v["old"]["settled_loose"])
print(f"\n新碰撞体拒收 {n_rej}/{len(out)}    原碰撞体拒收 {n_rej_old}/{len(out)}")
print("写入 /root/settle_gate_report_box.json")
