#!/bin/bash
# Both W3 arms at N=20, one per card. Tags are distinct from the N=5 artifacts
# so nothing already measured gets overwritten.
mkdir -p /root/w3_run
cd /root
bash /root/run_w3_loop.sh native 20 288 native20 0 > /root/w3_run/native20.launch.log 2>&1 &
A=$!
bash /root/run_w3_loop.sh gsplat 20 288 gsplat20 1 > /root/w3_run/gsplat20.launch.log 2>&1 &
B=$!
wait $A; echo "native20 rc=$?" >> /root/w3_run/both20.status
wait $B; echo "gsplat20 rc=$?" >> /root/w3_run/both20.status
echo "ALL_DONE $(date -Is)" >> /root/w3_run/both20.status
