#!/bin/bash
# x1: generate the two 90-degree orbits, render GT at the same poses, fit, VGGT.
source /root/miniconda3/etc/profile.d/conda.sh
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
RL=/root/miniconda3/envs/rlinf-train/bin/python
cd /root/x1_video/MotionPro && cp /root/x1_video/x1_motionpro_orbit.py .
conda activate ${MP_ENV:-motionpro}
for spec in "g90 gt" "z90 zoe"; do
  set -- $spec
  echo "===== generate $1 (depth=$2) ====="
  python -u x1_motionpro_orbit.py --tag $1 --deg 90 --depth $2 --seed 0 2>&1 | grep -v "Warning\|warn" | tail -12
  echo "===== GT render $1 ====="
  (cd /root/x1_video && $RL x1_render_gt.py --tag $1 2>&1 | tail -2)
done
echo "===== VGGT ====="
cd /root/x1_video
for t in g90 z90; do python -u x1_vggt.py --tag $t 2>&1 | grep -v "Warning\|warn" | tail -4; done
echo "===== fit ====="
conda activate appearance; cd /root/a07_testrepo/pipeline/appearance
python -u /root/x1_video/x1_fit.py --tags g90,z90 --out /root/x1_video/x1_fit_G01.json 2>&1 | grep -v 'Warning\|libEGL\|pci id' | tail -12
echo "===== ALL DONE ====="
