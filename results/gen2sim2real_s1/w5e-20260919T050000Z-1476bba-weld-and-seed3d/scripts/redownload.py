"""Re-fetch the assets for the Seed3D tasks whose download wrote a zero-byte file.

Two of three downloads landed empty: the waiter that gated the next step checked only
that the file existed, not that it had bytes.  The tasks themselves succeeded, so the
asset can be pulled again -- from the task record on disk if its URL is still valid, or
by re-querying the task, which is free.
"""
from __future__ import annotations

import glob
import json
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
BASE = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
KEY_FILE = r"C:\Users\admin\Desktop\.volc_ark_key.txt"


def key() -> str:
    text = open(KEY_FILE, encoding="utf-8-sig", errors="replace").read()
    return max(re.findall(r"ark-[A-Za-z0-9_\-]{10,}", text), key=len)


def fetch_task(tid: str, k: str) -> dict:
    req = urllib.request.Request(BASE + "/" + tid,
                                 headers={"Authorization": "Bearer " + k})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def main() -> int:
    k = key()
    # which outputs are missing or empty
    need = []
    for seed in (42, 43, 44):
        p = os.path.join(OUT, "tomato_sauce_seed%d.zip" % seed)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            need.append(seed)
    print("need re-download for seeds:", need)
    if not need:
        return 0

    # every task id we have on disk, newest last
    tasks = []
    for f in sorted(glob.glob(os.path.join(OUT, "task_*.json"))):
        tid = os.path.basename(f)[5:-5]
        tasks.append(tid)
    # plus anything the account lists that we may not have saved
    req = urllib.request.Request(BASE + "?page_size=10",
                                 headers={"Authorization": "Bearer " + k})
    with urllib.request.urlopen(req, timeout=120) as r:
        listing = json.loads(r.read().decode())
    for t in listing.get("items", listing.get("data", [])):
        if t.get("status") == "succeeded" and t.get("id") not in tasks:
            tasks.append(t["id"])
    print("candidate tasks:", tasks)

    urls = []
    for tid in tasks:
        d = fetch_task(tid, k)
        if d.get("status") != "succeeded":
            continue
        hits = [u for u in re.findall(r'https?://[^\s"\']+', json.dumps(d))
                if re.search(r"\.(zip|glb|obj)(\?|$)", u, re.I)]
        if hits:
            urls.append((tid, hits[0], d.get("usage")))
    for tid, _, usage in urls:
        print("  succeeded: %s  usage %s" % (tid, usage))

    # seed 42 came from the first task and is already on disk; the rest map onto the
    # seeds whose download landed empty, in submission order
    done_tid = "cgt-20260919164221-xlt2j"
    todo = [u for u in urls if u[0] != done_tid]
    for seed, (tid, url, usage) in zip(need, todo):
        dst = os.path.join(OUT, "tomato_sauce_seed%d.zip" % seed)
        with urllib.request.urlopen(url, timeout=900) as r, open(dst, "wb") as f:
            f.write(r.read())
        print("seed %d <- task %s  %.1f MB  usage %s"
              % (seed, tid, os.path.getsize(dst) / 1e6, usage))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
