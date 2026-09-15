#!/bin/bash
LOG=/root/mj313/chain2.log; exec > $LOG 2>&1
echo "=== chain2 start $(date -Is) ==="
for i in $(seq 1 240); do pgrep -f "ignore-installed" >/dev/null || break; sleep 15; done
pgrep -f "ignore-installed" >/dev/null && { echo "PIP_STILL_RUNNING_AFTER_60MIN"; exit 2; }
source /root/miniconda3/etc/profile.d/conda.sh; conda activate openvla-oft-mj313
pip check 2>&1 | grep -v ninja | head -3; python -c "import warp; print('warp', warp.__version__)"
echo "=== env suite rerun on mj313 (GPU 1) $(date -Is) ==="
bash /root/run_env_suite.sh openvla-oft-mj313 mj313b 1
tail -3 /root/mj313/suite_mj313b.log
echo "=== W3 native 5-episode smoke, pivot floor OFF, mj313 (GPU 1) $(date -Is) ==="
W3SCRIPT=/root/w3_closed_loop_mj313.py bash /root/run_w3_loop_env.sh native 5 288 native5_mj313 1 openvla-oft-mj313 > /root/mj313/w3_native5_mj313.log 2>&1
grep -E "^\[w3\]|NONFINITE-SUMMARY|Traceback|Error" /root/mj313/w3_native5_mj313.log | tail -14
echo "=== chain2 done $(date -Is) ==="
