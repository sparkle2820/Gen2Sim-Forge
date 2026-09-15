#!/bin/bash
# Staggered: native first; gsplat only after native has printed its first episode line (or 6 min), so the two
# processes never race on the Warp kernel cache for the same module.
mkdir -p /root/w3_run /root/mj313
rm -f /root/mj313/both20_mj313.status
export W3SCRIPT=/root/w3_closed_loop_mj313.py
bash /root/run_w3_loop_env.sh native 20 288 native20_mj313 1 openvla-oft-mj313 > /root/w3_run/native20_mj313.launch.log 2>&1 &
A=$!
for i in $(seq 1 72); do grep -q "t1 ep0 " /root/w3_run/native20_mj313.launch.log 2>/dev/null && break; grep -q "Traceback" /root/w3_run/native20_mj313.launch.log 2>/dev/null && break; sleep 5; done
echo "stagger released after $((i*5)) s" >> /root/mj313/both20_mj313.status
bash /root/run_w3_loop_env.sh gsplat 20 288 gsplat20_mj313 0 openvla-oft-mj313 > /root/w3_run/gsplat20_mj313.launch.log 2>&1 &
B=$!
wait $A; echo "native20_mj313 rc=$?" >> /root/mj313/both20_mj313.status
wait $B; echo "gsplat20_mj313 rc=$?" >> /root/mj313/both20_mj313.status
echo "ALL_DONE $(date -Is)" >> /root/mj313/both20_mj313.status
