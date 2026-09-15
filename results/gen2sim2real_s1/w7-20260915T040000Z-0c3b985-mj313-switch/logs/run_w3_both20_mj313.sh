#!/bin/bash
# Both W3 arms at N=20 on the mj313 stack (policy env openvla-oft-mj313, pivot floor OFF); gsplat service stays in `appearance`.
mkdir -p /root/w3_run /root/mj313
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > /root/mj313/both20_mj313.status
export W3SCRIPT=/root/w3_closed_loop_mj313.py
bash /root/run_w3_loop_env.sh native 20 288 native20_mj313 1 openvla-oft-mj313 > /root/w3_run/native20_mj313.launch.log 2>&1 &
A=$!
bash /root/run_w3_loop_env.sh gsplat 20 288 gsplat20_mj313 0 openvla-oft-mj313 > /root/w3_run/gsplat20_mj313.launch.log 2>&1 &
B=$!
wait $A; echo "native20_mj313 rc=$?" >> /root/mj313/both20_mj313.status
wait $B; echo "gsplat20_mj313 rc=$?" >> /root/mj313/both20_mj313.status
echo "ALL_DONE $(date -Is)" >> /root/mj313/both20_mj313.status
