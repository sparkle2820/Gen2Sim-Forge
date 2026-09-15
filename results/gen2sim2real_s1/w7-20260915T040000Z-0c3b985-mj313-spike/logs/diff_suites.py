"""Align two pytest junit XMLs per test case and group new failures by message."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict


def load(path):
    out = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        key = f"{tc.get('classname')}::{tc.get('name')}"
        status, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                status = tag
                msg = (el.get("message") or "")[:220].replace("\n", " ")
                if not msg:
                    msg = (el.text or "")[:220].replace("\n", " ")
                break
        out[key] = (status, msg)
    return out


base = load(sys.argv[1])
new = load(sys.argv[2])
print(f"baseline: {Counter(s for s, _ in base.values())}")
print(f"mj313   : {Counter(s for s, _ in new.values())}")

both_bad = [k for k in base if base[k][0] in ("failure", "error") and k in new and new[k][0] in ("failure", "error")]
new_bad = [k for k in new if new[k][0] in ("failure", "error") and (k not in base or base[k][0] == "passed")]
fixed = [k for k in base if base[k][0] in ("failure", "error") and k in new and new[k][0] == "passed"]
print(f"\nbad in BOTH (pre-existing): {len(both_bad)}")
for k in both_bad:
    print("  ", k, "|", base[k][1][:120])
print(f"\nfixed by upgrade: {len(fixed)}")
for k in fixed:
    print("  ", k)
print(f"\nNEW bad on mj313 only: {len(new_bad)}")
groups = defaultdict(list)
for k in new_bad:
    groups[new[k][1][:110]].append(k)
for msg, keys in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"\n  [{len(keys)}] {msg}")
    for k in keys[:6]:
        print("      ", k)
    if len(keys) > 6:
        print(f"       ... +{len(keys) - 6} more")
