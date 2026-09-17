source /root/miniconda3/etc/profile.d/conda.sh
export HF_ENDPOINT=https://hf-mirror.com CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
RL=/root/miniconda3/envs/rlinf-train/bin/python
cd /root/x1_video/MotionPro && cp /root/x1_video/x1_motionpro_orbit.py . && conda activate motionpro2
echo "===== generate z90,z30 (depth=zoe) ====="
python -u x1_motionpro_orbit.py --tags z90,z30 --degs 90,30 --depth zoe --seed 0 2>&1 | grep -v "Warning\|warn" | tail -14
echo "===== generate g30 (depth=gt) ====="
python -u x1_motionpro_orbit.py --tags g30 --degs 30 --depth gt --seed 0 2>&1 | grep -v "Warning\|warn" | tail -6
for t in z90 z30 g30; do echo "===== GT render $t ====="; (cd /root/x1_video && $RL x1_render_gt.py --tag $t 2>&1 | tail -2); done
cd /root/x1_video
for t in g90 z90 g30 z30; do echo "===== VGGT $t ====="; python -u x1_vggt.py --tag $t 2>&1 | grep -v "Warning\|warn" | tail -4; done
echo "===== fit ====="; conda activate appearance; cd /root/a07_testrepo/pipeline/appearance
python -u /root/x1_video/x1_fit.py --tags g90,z90,g30,z30 --out /root/x1_video/x1_fit_G01.json 2>&1 | grep -v 'Warning\|libEGL\|pci id' | tail -16
echo "===== pack ====="; cd /root/x1_video && $RL x1_pack_check.py g90,z90,g30,z30 2>&1 | tail -8
echo "===== MORE ALL DONE ====="
