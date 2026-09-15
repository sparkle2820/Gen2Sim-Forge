#!/bin/bash
# Same as run_w3_loop.sh but the policy-side conda env is a parameter.
# $1 arm (native|gsplat)  $2 episodes  $3 steps  $4 tag  $5 gpu  $6 policy env (default openvla-oft)
ARM=${1:-gsplat}; EPS=${2:-1}; STEPS=${3:-528}; TAG=${4:-$ARM}; GPU=${5:-0}; PENV=${6:-openvla-oft}
SOCK=/tmp/w3_gs_$TAG.sock
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p /root/w3_run
rm -f $SOCK /root/w3_run/ready_$TAG

if [ "$ARM" = "gsplat" ]; then
  ( conda activate appearance
    export CUDA_VISIBLE_DEVICES=$GPU
    python /root/w3_gs_service.py --socket $SOCK --asset A01 \
      --ready-file /root/w3_run/ready_$TAG > /root/w3_run/service_$TAG.log 2>&1 ) &
  SVC=$!
  for i in $(seq 1 180); do [ -f /root/w3_run/ready_$TAG ] && break; sleep 1; done
  if [ ! -f /root/w3_run/ready_$TAG ]; then
    echo "SERVICE DID NOT START"; tail -25 /root/w3_run/service_$TAG.log; exit 1
  fi
  echo "service ready: $(cat /root/w3_run/ready_$TAG)"
fi

conda activate $PENV
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=$GPU
python -c "import mujoco, mujoco_warp, warp; print('[w3] stack mujoco', mujoco.__version__, 'mujoco_warp', getattr(mujoco_warp,'__version__','?'), 'warp', warp.__version__)"
python ${W3SCRIPT:-/root/w3_closed_loop.py} --images $ARM \
  --checkpoint /root/turbovla_assets/weights/openvla-7b-oft-finetuned-libero-10 \
  --suite libero_10 --task-id 1 --episodes $EPS --steps $STEPS \
  --gs-socket $SOCK --save-frames 48 \
  --output /root/w3_run/$TAG.json 2>&1 | grep -v 'Module \|took .* ms\|^Warp \|^   \|^Kernel cache' | tail -60
RC=$?
if [ "$ARM" = "gsplat" ]; then kill $SVC 2>/dev/null; wait $SVC 2>/dev/null; rm -f $SOCK; fi
exit $RC
