"""Fetch one finished Seed3D task's asset by id, verifying the archive before declaring success."""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
import zipfile

BASE = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
KEY_FILE = r"C:\Users\admin\Desktop\.volc_ark_key.txt"


def main() -> int:
    tid, dst = sys.argv[1], sys.argv[2]
    text = open(KEY_FILE, encoding="utf-8-sig", errors="replace").read()
    k = max(re.findall(r"ark-[A-Za-z0-9_\-]{10,}", text), key=len)
    req = urllib.request.Request(BASE + "/" + tid, headers={"Authorization": "Bearer " + k})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    print("task", tid, d.get("status"), d.get("usage"))
    urls = [u for u in re.findall(r'https?://[^\s"\']+', json.dumps(d))
            if re.search(r"\.(zip|glb|obj)(\?|$)", u, re.I)]
    if not urls:
        print("no asset url on this task")
        return 1
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(urls[0], timeout=900) as r, open(dst, "wb") as f:
                f.write(r.read())
        except Exception as exc:  # noqa: BLE001
            print("attempt %d: %s" % (attempt, exc))
            continue
        size = os.path.getsize(dst)
        if size and (not dst.endswith(".zip") or zipfile.is_zipfile(dst)):
            print("ok: %s  %.1f MB on attempt %d" % (dst, size / 1e6, attempt))
            return 0
        print("attempt %d: %d bytes / unreadable" % (attempt, size))
    print("FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
