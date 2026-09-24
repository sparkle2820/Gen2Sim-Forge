#!/bin/bash
# D3h：等 D3r 链结束并还原 → 构建 → 自检 → 等预先登记放行（/root/d3h_go）→ 评测 → 判读 → 还原。
set -u
cd /root
until grep -qE "D3r 全流程完成|不启动|中止" /root/d3r_chain.log 2>/dev/null; do sleep 30; done
grep -q "D3r 全流程完成" /root/d3r_chain.log || { echo "D3r 链没有正常结束，D3h 不启动"; exit 1; }
bash /root/run_d3h_build.sh > /root/d3h_build.log 2>&1
grep -q "D3h 构建完成" /root/d3h_build.log || { echo "构建未完成，不启动评测"; tail -8 /root/d3h_build.log; exit 1; }
NF=$(sed -n '/4\/5 加载自检/,/5\/5 摆放核验/p' /root/d3h_build.log \
     | grep -E "^\s+(OK|FAIL)" | grep -v wine_bottle_red_main | grep -c FAIL)
[ "$NF" != "0" ] && { echo "加载自检失败 $NF 个，不启动评测"; exit 1; }
grep -q "在原包围盒内: \*\*否" /root/d3h_build.log && { echo "有件出了原包围盒，不启动评测"; exit 1; }
echo "构建通过，等预先登记放行（/root/d3h_go）"
for i in $(seq 1 240); do [ -f /root/d3h_go ] && break; sleep 30; done
[ -f /root/d3h_go ] || { echo "2 小时未放行，还原后退出"; python -c "import libero_swap; libero_swap.restore()"; exit 1; }
pgrep -f "[r]un_libero_eval" >/dev/null && { echo "有别的评测在跑，不启动"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M%S); LOG=/root/m2_d3h_$STAMP.log
echo "评测日志: $LOG"
cp /root/m2_c11_inner.sh /root/m2_d3h_inner.sh
bash /root/m2_d3h_inner.sh > "$LOG" 2>&1 < /dev/null
sleep 5
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
python d3h_verdict.py
echo
echo "=== 还原 ==="
python -c "import libero_swap; libero_swap.restore()"
python count_prims.py 2>&1 | grep -E "资产状态"
echo "=== D3h 全流程完成 ==="
