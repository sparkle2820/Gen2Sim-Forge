#!/bin/bash
# Score the H3 first/last-frame orbit with the x1 harness: VGGT pose recovery
# against the archived g90 target poses, and the same "gen vs render-at-target
# vs input" PSNR table x1 used.  Frames arrive in /root/x1_video/gen/h3fl90/frames.
set -u
source /root/miniconda3/etc/profile.d/conda.sh
export HF_ENDPOINT=https://hf-mirror.com CUDA_VISIBLE_DEVICES=0
T=h3fl90; G=/root/x1_video/gen/$T; RUN=/root/w5_appearance/run
mkdir -p $G/frames
# target poses: the same 16-pose 90-degree world-z orbit g90 archived.  Only the
# two endpoints were GIVEN to the model; the 14 interior targets are the uniform
# orbit the prompt asked for, which is what VGGT is being asked to confirm or deny.
python3 - <<'PY'
import json
m = json.load(open("/root/x1_video/gen/g90/poses.json"))
m["tag"] = "h3fl90"
m["note"] = ("MiniMax H3 flf2v: frames 0 and 15 were rendered from G01 at these exact poses and given "
             "to the model; interior poses are the uniform 90-deg orbit the prompt requested, NOT a "
             "conditioning signal the model saw")
m["generator"] = "MiniMax H3 (Hailuo 3.0) fl2va pruned int8_convrot, 512x320, 39 frames, turbo+teacache, seed 12345"
for k in ("gen_s", "load_s", "peak_vram_gib", "motion_bucket_id", "mask_fraction_per_frame"):
    m.pop(k, None)
json.dump(m, open("/root/x1_video/gen/h3fl90/poses.json", "w"), indent=1)
print("poses.json written (16 targets, endpoints exact)")
PY
# the same-pose GT renders: identical targets to g90, so reuse them under the new tag
cp $RUN/camera_x1g90_G01.json $RUN/camera_x1${T}_G01.json
rm -rf $RUN/conditioning/G01/gt_x1$T && cp -r $RUN/conditioning/G01/gt_x1g90 $RUN/conditioning/G01/gt_x1$T
cd /root/x1_video && conda activate motionpro2
echo "===== VGGT on H3 frames vs g90 (MotionPro) ====="
python -u x1_vggt.py --tag $T 2>&1 | grep -v "Warning\|warn" | tail -4
echo "===== frame-wise PSNR: gen vs render-at-target vs input ====="
/root/miniconda3/envs/rlinf-train/bin/python - <<'PY'
import json, numpy as np
from PIL import Image
RUN="/root/w5_appearance/run"; T="h3fl90"
def psnr(a,b):
    m=float(np.mean((a.astype(np.float32)-b.astype(np.float32))**2)); return 99.0 if m==0 else 10*np.log10(255**2/m)
gt=[np.asarray(Image.open(f"{RUN}/conditioning/G01/gt_x1{T}/rgb/cam{1000+i:03d}.png").convert("RGB")) for i in range(16)]
rows=[]
for tag in ("h3fl90","g90"):
    gen=[np.asarray(Image.open(f"/root/x1_video/gen/{tag}/frames/f{i:02d}.png").convert("RGB").resize((512,320))) for i in range(16)]
    pt=[psnr(gen[i],gt[i]) for i in range(16)]; pi=[psnr(gen[i],gt[0]) for i in range(16)]
    rows.append((tag,pt,pi))
    print("%-7s vs render@target f0/f5/f10/f15: %s | vs input frame: %s" % (tag,[round(v,1) for v in pt[::5]],[round(v,1) for v in pi[::5]]))
json.dump({t:{"vs_target":a,"vs_input":b} for t,a,b in rows}, open("/root/x1_video/gen/h3fl90/psnr.json","w"), indent=1)
PY
echo "===== contact sheet ====="
/root/miniconda3/envs/rlinf-train/bin/python - <<'PY'
import numpy as np
from PIL import Image, ImageDraw
RUN="/root/w5_appearance/run"; rows=[]
for i in (0,5,10,15):
    h3=np.asarray(Image.open(f"/root/x1_video/gen/h3fl90/frames/f{i:02d}.png").convert("RGB").resize((512,320)))
    mp=np.asarray(Image.open(f"/root/x1_video/gen/g90/frames/f{i:02d}.png").convert("RGB"))
    gt=np.asarray(Image.open(f"{RUN}/conditioning/G01/gt_x1h3fl90/rgb/cam{1000+i:03d}.png").convert("RGB"))
    def lab(a,t):
        im=Image.fromarray(a); d=ImageDraw.Draw(im); d.rectangle([0,0,8+7*len(t),16],fill=(0,0,0)); d.text((4,2),t,fill=(255,255,255)); return np.asarray(im)
    rows.append(np.concatenate([lab(h3,f"MiniMax H3 flf2v f{i:02d}"),lab(mp,f"MotionPro g90 f{i:02d}"),lab(gt,"MuJoCo render, target pose")],axis=1))
Image.fromarray(np.concatenate(rows,axis=0)).save("/root/x1_video/gen/h3fl90/sheet_h3_vs_motionpro_vs_render.png"); print("sheet written")
PY
echo "===== H3 SCORE DONE ====="
