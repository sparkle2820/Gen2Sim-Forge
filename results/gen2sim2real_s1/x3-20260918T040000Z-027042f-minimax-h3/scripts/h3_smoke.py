"""H3 smoke for Gen2Sim2Real: first/last-frame-to-video between two KNOWN poses.

x1 asked a video model to invent a 90-degree orbit from one image and got an
image-domain warp.  This asks a different, better-constrained question: given
the true frame at azimuth 45 deg and the true frame at 135 deg (both rendered
from the G01 mesh, poses exact), does the model fill in a plausible orbit whose
frames sit near the intermediate poses?  Endpoints are known exactly, so the
only unknown is the interior -- which VGGT can then be asked about.

Runs against the local gateway (loopback, API key), 512x320 = the renders'
own size (both multiples of 32), 39 frames, turbo+teacache.  Writes the mp4,
extracts every frame, and picks 16 evenly spaced ones (endpoints included) in
the x1 layout so x1_vggt.py / x1_pack_check.py can score them unchanged.
"""
import json
import os
import sys
import time
import urllib.request

import av  # PyAV ships with the ComfyUI venv
import numpy as np
from PIL import Image

B = "http://127.0.0.1:8080"
KEY = os.environ["H3_KEY"]
HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "g01_gt")
OUT = os.path.join(HERE, "out_fl90")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
PROMPT = ("Product turntable shot of a single tomato sauce can standing on a black "
          "background. The can does not move; the camera slowly orbits a quarter turn "
          "around it at constant height, keeping the can centered and fully in frame. "
          "Studio lighting, no other objects, no hands, no text overlays.")


def req(method, path, data=None, headers=None, raw=None):
    h = {"Authorization": "Bearer " + KEY}
    if headers:
        h.update(headers)
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    if data is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(B + path, data=body, method=method, headers=h)
    with urllib.request.urlopen(r, timeout=120) as resp:
        return resp.status, resp.read()


def upload(path):
    boundary = "----h3smoke"
    name = os.path.basename(path)
    payload = (("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
                "Content-Type: image/png\r\n\r\n" % (boundary, name)).encode()
               + open(path, "rb").read() + ("\r\n--%s--\r\n" % boundary).encode())
    st, body = req("POST", "/v1/assets", raw=payload,
                   headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
    j = json.loads(body)
    print("uploaded", name, "->", j)
    return j["asset_id"]


def main():
    first = upload(os.path.join(GT, "cam1000.png"))
    last = upload(os.path.join(GT, "cam1015.png"))
    job = {"mode": "flf2v", "prompt": PROMPT, "width": 512, "height": 320, "length": 39,
           "accel": "turbo_teacache", "seed": 12345, "first_frame": first, "last_frame": last}
    st, body = req("POST", "/v1/jobs", data=job)
    j = json.loads(body)
    print("submitted", st, j)
    jid = j["job_id"]
    t0 = time.time()
    while True:
        st, body = req("GET", "/v1/jobs/" + jid)
        j = json.loads(body)
        if j["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(3)
    wall = time.time() - t0
    print("job", j["status"], "in %.0f s" % wall, json.dumps(j.get("result") or j.get("error"))[:300])
    if j["status"] != "succeeded":
        sys.exit(1)
    url = j["result"]["video_url"]
    mp4 = os.path.join(OUT, "h3_fl90.mp4")
    with urllib.request.urlopen(B + url, timeout=120) as resp:
        open(mp4, "wb").write(resp.read())
    frames = []
    with av.open(mp4) as c:
        for fr in c.decode(video=0):
            frames.append(fr.to_ndarray(format="rgb24"))
    print("decoded", len(frames), "frames", frames[0].shape)
    idx = [int(round(i * (len(frames) - 1) / 15)) for i in range(16)]
    for k, i in enumerate(idx):
        Image.fromarray(frames[i]).save(os.path.join(OUT, "frames", "f%02d.png" % k))
    # endpoint fidelity: how far the generated endpoints sit from the frames we gave it
    g0 = np.asarray(Image.open(os.path.join(GT, "cam1000.png")).convert("RGB")).astype(np.float32)
    g15 = np.asarray(Image.open(os.path.join(GT, "cam1015.png")).convert("RGB")).astype(np.float32)
    def psnr(a, b):
        m = float(np.mean((a.astype(np.float32) - b) ** 2)); return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)
    meta = {"job": j, "wall_s": wall, "n_frames": len(frames), "picked": idx,
            "psnr_first_vs_given": psnr(frames[0], g0), "psnr_last_vs_given": psnr(frames[-1], g15),
            "prompt": PROMPT, "size": [512, 320], "length": 39, "accel": "turbo_teacache", "seed": 12345}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print("endpoint PSNR first %.2f dB, last %.2f dB -> %s" % (meta["psnr_first_vs_given"], meta["psnr_last_vs_given"], OUT))


if __name__ == "__main__":
    main()
