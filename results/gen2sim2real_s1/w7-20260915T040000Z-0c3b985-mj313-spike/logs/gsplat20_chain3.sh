#!/bin/bash
# 1) gsplat arm N=20 alone with the DEFAULT (pre-populated) warp cache, nothing else on the box.
# 2) discriminator: native arm 1 episode with a FRESH empty cache dir (expect the same KeyError if H2 holds).
# 3) pairing check.
LOG=/root/mj313/chain3.log; exec > $LOG 2>&1
mkdir -p /root/mj313; rm -f /root/mj313/chain3.done
unset WARP_CACHE_PATH
export W3SCRIPT=/root/w3_closed_loop_mj313.py
echo "=== gsplat20 alone, default cache $(date -Is) ==="
bash /root/run_w3_loop_env.sh gsplat 20 288 gsplat20_mj313 0 openvla-oft-mj313 > /root/w3_run/gsplat20_mj313.launch.log 2>&1
grep -E "Kernel cache|^\[w3\] (wrote|timing)|NONFINITE|Traceback|KeyError" /root/w3_run/gsplat20_mj313.launch.log | cut -c1-260 | tail -6
echo "gsplat20 successes: $(grep -c 'cpu=True warp=True' /root/w3_run/gsplat20_mj313.launch.log)"
echo "=== discriminator: native 1 ep, FRESH cache dir $(date -Is) ==="
export WARP_CACHE_PATH=/root/.cache/warp_mj313_fresh_probe; rm -rf $WARP_CACHE_PATH
bash /root/run_w3_loop_env.sh native 1 288 native1_mj313_freshcache 1 openvla-oft-mj313 > /root/w3_run/native1_mj313_freshcache.launch.log 2>&1
grep -E "Kernel cache|^\[w3\] (native|wrote)|Traceback|KeyError" /root/w3_run/native1_mj313_freshcache.launch.log | cut -c1-200 | tail -5
unset WARP_CACHE_PATH
source /root/miniconda3/etc/profile.d/conda.sh; conda activate openvla-oft
echo "=== pairing mj313: native vs gsplat ==="
python /root/check_pairing.py /root/w3_run/native20_mj313.json /root/w3_run/gsplat20_mj313.json 2>&1 | grep -v gs_service
echo "=== chain3 done $(date -Is) ==="; echo done > /root/mj313/chain3.done
