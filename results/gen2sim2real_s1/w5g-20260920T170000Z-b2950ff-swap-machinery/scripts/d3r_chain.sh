#!/bin/bash
# D3r：构建 → 自检 → 评测 → 判读 → 还原。任何一步不过就停在原地，不改别人的进程。
set -u
cd /root
bash /root/run_d3r_build.sh > /root/d3r_build.log 2>&1
grep -q "D3r 构建完成" /root/d3r_build.log || { echo "构建未完成，不启动评测"; tail -8 /root/d3r_build.log; exit 1; }
NF=$(sed -n '/4\/5 加载自检/,/5\/5 摆放核验/p' /root/d3r_build.log \
     | grep -E "^\s+(OK|FAIL)" | grep -v wine_bottle_red_main | grep -c FAIL)
[ "$NF" != "0" ] && { echo "加载自检失败 $NF 个（已排除孤儿），不启动评测"; exit 1; }
grep -q "在原包围盒内: \*\*否" /root/d3r_build.log && { echo "有件出了原包围盒，不启动评测"; exit 1; }
pgrep -f "[r]un_libero_eval" >/dev/null && { echo "有别的评测在跑，不启动"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M%S); LOG=/root/m2_d3r_$STAMP.log
echo "评测日志: $LOG"
cp /root/m2_c11_inner.sh /root/m2_d3r_inner.sh
bash /root/m2_d3r_inner.sh > "$LOG" 2>&1 < /dev/null
echo "$LOG" > /root/m2_latest_log
sleep 5
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
python d3r_verdict.py
echo
echo "=== 还原 ==="
python -c "import libero_swap; libero_swap.restore()"
python count_prims.py 2>&1 | grep -E "资产状态"
echo "=== D3r 全流程完成 ==="
