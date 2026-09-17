set -u
source /root/miniconda3/etc/profile.d/conda.sh
export MUJOCO_GL=egl HF_HUB_OFFLINE=1
RUN=/root/w5_appearance/run_a08; mkdir -p /root/x2 $RUN
for s in w5_dense_plan w5_dense_render; do sed -e 's/for a in ("G01",):/for a in (sys.argv[1],):/' -e 's/for asset in ("G01",):/for asset in (sys.argv[1],):/' -e 's#"/root/w5_appearance/run"#os.environ.get("S3_RUN", "/root/w5_appearance/run")#g' -e '1i import sys, os' /root/$s.py > /root/x2/x2_${s#w5_}.py; done
grep -n "S3_RUN\|sys.argv" /root/x2/x2_dense_plan.py /root/x2/x2_dense_render.py | head
export S3_RUN=$RUN
conda activate appearance; cd /root/a07_testrepo/pipeline/appearance
echo "===== import A08 ====="; python -u stage1a_asset_import.py --inventory /root/x2/asset-inventory-A08.json --run-dir $RUN --assets A08 2>&1 | tail -3
echo "===== cameras ====="; python -u stage1a_camera_plan.py --provenance $RUN/canonical_asset/A08/provenance.json --out-dir $RUN 2>&1 | tail -2
python -u /root/x2/x2_dense_plan.py A08 2>&1 | tail -1
echo "===== conditioning ====="; python -u stage1a_conditioning.py --run-dir $RUN --assets A08 2>&1 | grep -v 'libEGL\|pci id' | tail -3
python -u /root/x2/x2_dense_render.py A08 2>&1 | grep -v 'libEGL\|pci id' | tail -1
echo "===== dense fit + save A08 ====="; python -u /root/x2/x2_dense_fit_save.py --asset A08 --run $RUN --out /root/x2/gs_dense_A08.npz 2>&1 | grep -v 'Warning\|libEGL\|pci id' | tail -2
echo "===== A08 S3 DONE ====="
