#!/bin/bash
# W5 step 7: one closed-loop arm on libero_10 t0 (tomato sauce).
# $1 images(native|gsplat) $2 episodes $3 steps $4 tag $5 gpu $6 asset(A08|G01) $7 swap("" or obj=xml)
IMAGES=${1:-native}; EPS=${2:-50}; STEPS=${3:-352}; TAG=${4:-x2}; GPU=${5:-0}
ASSET=${6:-A08}; SWAP=${7:-}; TASK=0; PENV=openvla-oft-mj313
SOCK=/tmp/x2_gs_$TAG.sock
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p /root/x2/run
rm -f $SOCK /root/x2/run/ready_$TAG
export WARP_CACHE_PATH=/root/.cache/warp_x2_$TAG
if [ "$IMAGES" = "gsplat" ]; then
  ( conda activate appearance
    export CUDA_VISIBLE_DEVICES=$GPU
    python /root/w3_gs_service.py --socket $SOCK --asset $ASSET --packages /root/asset_packages \
      --ready-file /root/x2/run/ready_$TAG > /root/x2/run/service_$TAG.log 2>&1 ) &
  SVC=$!
  for i in $(seq 1 180); do [ -f /root/x2/run/ready_$TAG ] && break; sleep 1; done
  if [ ! -f /root/x2/run/ready_$TAG ]; then echo "SERVICE DID NOT START"; tail -25 /root/x2/run/service_$TAG.log; exit 1; fi
  echo "service ready: $(cat /root/x2/run/ready_$TAG)"
fi
conda activate $PENV
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$GPU
python /root/x2/x2_closed_loop.py --images $IMAGES \
  --checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --suite libero_10 --task-id $TASK --episodes $EPS --steps $STEPS \
  --target tomato_sauce --asset $ASSET --packages /root/asset_packages \
  --swap-object "$SWAP" \
  --gs-socket $SOCK --save-frames 48 \
  --output /root/x2/run/$TAG.json 2>&1 | grep -vE 'Module |took .* ms|^Warp |^   |^Kernel cache|robosuite WARNING|^\[info\]' | tail -80
RC=$?
if [ "$IMAGES" = "gsplat" ]; then kill $SVC 2>/dev/null; wait $SVC 2>/dev/null; rm -f $SOCK; fi
echo "X2_RC=$RC"
touch /root/x2/run/done_$TAG
exit $RC
