#!/bin/bash
# gsplat arm ALONE, 1 episode: first on GPU 1 (where native worked), then on GPU 0.
mkdir -p /root/mj313; rm -f /root/mj313/gsplat_iso.done
export W3SCRIPT=/root/w3_closed_loop_mj313.py
bash /root/run_w3_loop_env.sh gsplat 1 288 gsplat1_mj313_gpu1 1 openvla-oft-mj313 > /root/w3_run/gsplat1_mj313_gpu1.launch.log 2>&1
echo "gpu1 rc=$?" >> /root/mj313/gsplat_iso.status
bash /root/run_w3_loop_env.sh gsplat 1 288 gsplat1_mj313_gpu0 0 openvla-oft-mj313 > /root/w3_run/gsplat1_mj313_gpu0.launch.log 2>&1
echo "gpu0 rc=$?" >> /root/mj313/gsplat_iso.status
echo done > /root/mj313/gsplat_iso.done
