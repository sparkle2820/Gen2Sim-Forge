#!/bin/bash
# N-world scaling with the gsplat service attached. No policy: inference is
# measured separately so the two cannot OOM each other.
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p /root/scale
SOCK=/tmp/scale_gs.sock
rm -f $SOCK /root/scale/ready
( conda activate appearance
  export CUDA_VISIBLE_DEVICES=0
  python /root/w3_gs_service.py --socket $SOCK --asset A01 \
    --ready-file /root/scale/ready > /root/scale/service.log 2>&1 ) &
SVC=$!
for i in $(seq 1 180); do [ -f /root/scale/ready ] && break; sleep 1; done
[ -f /root/scale/ready ] || { echo "SERVICE FAILED"; tail -20 /root/scale/service.log; exit 1; }
echo "service ready"
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH=/root/.cache/warp_scale
python /root/scale_probe.py --worlds 1,2,4,8,16,32 --steps 10 --task-id 7 \
  --gpu 0 --gs-socket $SOCK --output /root/scale/scale_n.json 2>&1 \
  | grep -vE "^Module |took .* ms|^Warp |^   |^Kernel cache" | tail -40
kill $SVC 2>/dev/null; rm -f $SOCK
