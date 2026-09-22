#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""列出 libero_10 每个任务场景里实际包含的物体（含任务名未提的干扰物）。
用途：判定单件替换条件（C3 只换 tomato_sauce、C5 只换 milk）到底影响哪些任务。
"""
import os, sys, glob, re
sys.path.insert(0, "/root")
os.environ.setdefault("LIBERO_ROOT", "/root/openvla-oft/LIBERO")
from libero_swap import CATS

BDDL = "/root/openvla-oft/LIBERO/libero/libero/bddl_files/libero_10"
files = sorted(glob.glob(os.path.join(BDDL, "*.bddl")))
if not files:
    for root, _, fs in os.walk("/root/openvla-oft/LIBERO/libero/libero/bddl_files"):
        if "libero_10" in root or "10" in os.path.basename(root):
            files += [os.path.join(root, f) for f in fs if f.endswith(".bddl")]
    files = sorted(set(files))
print(f"找到 {len(files)} 个 bddl\n")
for i, f in enumerate(files):
    txt = open(f, errors="replace").read()
    m = re.search(r"\(:objects(.*?)\)\s*\(:", txt, re.S)
    body = m.group(1) if m else txt
    hits = sorted({c for c in CATS if re.search(r"\b" + re.escape(c) + r"\b", body)})
    print(f"T{i+1:<2d} {os.path.basename(f)[:58]:58s}")
    print(f"     含: {', '.join(hits) if hits else '（无 CATS 件）'}")
