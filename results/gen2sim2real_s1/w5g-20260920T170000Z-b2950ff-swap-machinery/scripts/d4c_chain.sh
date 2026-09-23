#!/bin/bash
set -u
until grep -qE "D4c 构建完成|自检失败|中止" /root/d4c_build.log 2>/dev/null; do sleep 10; done
grep -q "D4c 构建完成" /root/d4c_build.log || { echo "构建未通过，不启动评测"; tail -6 /root/d4c_build.log; exit 1; }
pkill -f run_libero_eval 2>/dev/null; sleep 4
STAMP=$(date +%Y%m%d_%H%M%S); LOG=/root/m2_d4c_$STAMP.log
echo "log: $LOG"
cp /root/m2_c11_inner.sh /root/m2_d4c_inner.sh
setsid bash /root/m2_d4c_inner.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG" > /root/m2_latest_log
sleep 70
ps -eo pid,args | grep -F run_libero_eval | grep -v grep | head -1 || echo "（进程未起）"
until ! pgrep -f "[r]un_libero_eval" >/dev/null; do sleep 15; done
sleep 8
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
cd /root
python d4c_verdict.py
echo
echo "=== 还原 ==="
python -c "import libero_swap; libero_swap.restore()"
python count_prims.py 2>&1 | grep -E "资产状态"
echo "=== D4c 全流程完成 ==="
