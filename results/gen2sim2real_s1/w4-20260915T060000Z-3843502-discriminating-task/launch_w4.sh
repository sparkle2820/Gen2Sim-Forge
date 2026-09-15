#!/bin/bash
# Wait for the screen to release both GPUs, then run W4's two arms on t7.
until [ -f /root/w4_screen/done_A ] && [ -f /root/w4_screen/done_B ]; do sleep 30; done
sleep 10
rm -rf /root/w4_run; mkdir -p /root/w4_run
( nohup bash /root/run_w4.sh native 50 312 w4_native_t7 0 7 openvla-oft-mj313 > /root/w4_run/native.log 2>&1 & )
( nohup bash /root/run_w4.sh gsplat 50 312 w4_gsplat_t7 1 7 openvla-oft-mj313 > /root/w4_run/gsplat.log 2>&1 & )
echo "W4_LAUNCHED $(date -u +%H:%M:%S)"
