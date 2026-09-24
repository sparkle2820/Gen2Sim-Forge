"""Seed3D 2.0 on Volcano Ark, one arm of the generator comparison.

Same input image and same seeds the other two generators got, so the asset that comes
back can meet the identical S2 rule.  This is a PAID cloud API: it runs one job first
and prints whatever usage the response reports, so the cost of a full three-seed run is
known before it is spent.

The API key is read from the file the user placed on disk and is never printed, never
written into any artefact, and never included in a saved response -- responses are
scrubbed before they touch the scratchpad.

Input images are sent as a base64 data URI rather than a public URL, so the render never
leaves for a third-party host beyond the model endpoint itself.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request

KEY_FILE = r"C:\Users\admin\Desktop\.volc_ark_key.txt"
BASE = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
MODEL = "doubao-seed3d-2-0-260328"


def load_key() -> str:
    with open(KEY_FILE, encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    hits = re.findall(r"ark-[A-Za-z0-9_\-]{10,}", text)
    if not hits:
        raise SystemExit("no ark-... key found in %s" % KEY_FILE)
    return max(hits, key=len)


def scrub(obj, key: str):
    """Remove the key from anything before it is printed or saved."""
    s = json.dumps(obj, ensure_ascii=False)
    return json.loads(s.replace(key, "<REDACTED>"))


def data_uri(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode())


def call(method: str, url: str, key: str, payload=None):
    """GET 轮询遇到瞬时网络错误就重试；POST 不重试（重试可能重复计费）。

    2026-09-24：6 个并行任务里 3 个在轮询时撞上 WinError 10054/10060，任务本身已被受理，
    旧写法直接崩掉、丢了任务号之外的一切。
    """
    tries = 6 if method == "GET" else 1
    for attempt in range(1, tries + 1):
        try:
            return _call_once(method, url, key, payload)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            if attempt == tries:
                raise
            print("  %s 网络错误（第 %d 次）：%s，20 s 后重试" % (method, attempt, str(exc)[:80]), flush=True)
            time.sleep(20)


def _call_once(method: str, url: str, key: str, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:  # noqa: BLE001
            return e.code, {"raw": raw[:2000]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--task", default=None,
                    help="续接一个已受理的任务号：只轮询与下载，不再提交（不重复计费）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="asset")
    ap.add_argument("--flags", default="--subdivisionlevel high --fileformat glb")
    ap.add_argument("--seed", type=int, default=None,
                    help="appended as --seed N when the API accepts it")
    args = ap.parse_args()

    key = load_key()
    os.makedirs(args.out, exist_ok=True)
    text = args.flags + (" --seed %d" % args.seed if args.seed is not None else "")
    if not args.task:
        if not args.image:
            raise SystemExit("--image is required unless --task is given")
        payload = {"model": MODEL, "content": [
            {"type": "text", "text": " " + text},
            {"type": "image_url", "image_url": {"url": data_uri(args.image)}}]}
        print("submitting %s  flags: %s  image %.1f KB"
              % (MODEL, text, os.path.getsize(args.image) / 1024), flush=True)

    if args.task:
        job = args.task
        print("resuming task %s (no new submission)" % job, flush=True)
    else:
        st, body = call("POST", BASE, key, payload)
        body = scrub(body, key)
        if st >= 300 or "id" not in body:
            print("create failed: HTTP %d\n%s" % (st, json.dumps(body, ensure_ascii=False,
                                                                 indent=1)[:1500]))
            return 1
        job = body["id"]
        print("task %s accepted" % job, flush=True)

    t0 = time.time()
    while True:
        st, body = call("GET", BASE + "/" + job, key)
        body = scrub(body, key)
        status = body.get("status", "?")
        if status in ("succeeded", "failed", "cancelled"):
            break
        if time.time() - t0 > 1800:
            print("timed out after 30 min, last status %s" % status)
            return 1
        time.sleep(10)
    wall = time.time() - t0
    print("task %s in %.0f s" % (status, wall), flush=True)
    print("usage/billing fields: %s" % json.dumps(
        {k: v for k, v in body.items() if k in ("usage", "billing", "model", "error")},
        ensure_ascii=False)[:800], flush=True)

    with open(os.path.join(args.out, "task_%s.json" % job), "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=1)
    if status != "succeeded":
        print(json.dumps(body, ensure_ascii=False, indent=1)[:1500])
        return 1

    # find the asset url wherever the response puts it
    urls = re.findall(r'https?://[^\s"\']+', json.dumps(body))
    mesh = [u for u in urls if re.search(r"\.(glb|obj|zip|usdz?|fbx)(\?|$)", u, re.I)]
    print("asset urls: %s" % [u.split("?")[0][-60:] for u in mesh] or urls[:3], flush=True)
    for i, u in enumerate(mesh or urls[:1]):
        ext = (re.search(r"\.(glb|obj|zip|usdz?|fbx)", u, re.I) or [".bin"])[0]
        dst = os.path.join(args.out, "%s_seed%s%s"
                           % (args.name, args.seed if args.seed is not None else "x", ext))
        # retry and verify: two of the first three downloads wrote a zero-byte file while
        # the task itself had succeeded, and the step that consumed them only checked that
        # the path existed.  A download is done when it has bytes and the archive opens.
        for attempt in range(1, 5):
            try:
                with urllib.request.urlopen(u, timeout=900) as r, open(dst, "wb") as f:
                    f.write(r.read())
            except Exception as exc:  # noqa: BLE001
                print("  attempt %d failed: %s" % (attempt, exc), flush=True)
                continue
            size = os.path.getsize(dst)
            if size == 0:
                print("  attempt %d wrote 0 bytes" % attempt, flush=True)
                continue
            if ext.lower() == ".zip":
                import zipfile
                if not zipfile.is_zipfile(dst):
                    print("  attempt %d: not a readable zip (%d bytes)" % (attempt, size),
                          flush=True)
                    continue
            print("downloaded %s (%.1f MB) on attempt %d" % (dst, size / 1e6, attempt),
                  flush=True)
            break
        else:
            print("DOWNLOAD FAILED for task %s after 4 attempts" % job, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
