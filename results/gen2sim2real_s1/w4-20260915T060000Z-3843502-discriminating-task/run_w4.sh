#!/bin/bash
# W4: one closed-loop arm on a chosen task.
# $1 arm(native|gsplat) $2 episodes $3 steps $4 tag $5 gpu $6 task-id $7 policy-env
ARM=${1:-native}; EPS=${2:-50}; STEPS=${3:-312}; TAG=${4:-w4}; GPU=${5:-0}
TASK=${6:-7}; PENV=${7:-openvla-oft-mj313}
SOCK=/tmp/w4_gs_$TAG.sock
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p /root/w4_run
rm -f $SOCK /root/w4_run/ready_$TAG
# One Warp cache per process: the CCD guard repairs an in-process build, but two
# processes writing one cache directory is a separate question and untested.
export WARP_CACHE_PATH=/root/.cache/warp_w4_$TAG

if [ "$ARM" = "gsplat" ]; then
  ( conda activate appearance
    export CUDA_VISIBLE_DEVICES=$GPU
    python /root/w3_gs_service.py --socket $SOCK --asset A01 \
      --ready-file /root/w4_run/ready_$TAG > /root/w4_run/service_$TAG.log 2>&1 ) &
  SVC=$!
  for i in $(seq 1 180); do [ -f /root/w4_run/ready_$TAG ] && break; sleep 1; done
  if [ ! -f /root/w4_run/ready_$TAG ]; then
    echo "SERVICE DID NOT START"; tail -25 /root/w4_run/service_$TAG.log; exit 1
  fi
  echo "service ready: $(cat /root/w4_run/ready_$TAG)"
fi

conda activate $PENV
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=$GPU
python -c "import mujoco, mujoco_warp, warp; print('[w4] stack', mujoco.__version__, mujoco_warp.__version__, warp.__version__)" 2>/dev/null || true
python /root/w3_closed_loop.py --images $ARM \
  --checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --suite libero_10 --task-id $TASK --episodes $EPS --steps $STEPS \
  --gs-socket $SOCK --save-frames 48 \
  --output /root/w4_run/$TAG.json 2>&1 | grep -vE 'Module |took .* ms|^Warp |^   |^Kernel cache' | tail -70
RC=$?
if [ "$ARM" = "gsplat" ]; then kill $SVC 2>/dev/null; wait $SVC 2>/dev/null; rm -f $SOCK; fi
echo "W4_RC=$RC"
touch /root/w4_run/done_$TAG
exit $RC
