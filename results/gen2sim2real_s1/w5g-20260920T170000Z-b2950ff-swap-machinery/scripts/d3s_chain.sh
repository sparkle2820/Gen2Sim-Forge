#!/bin/bash
# D3s：构建 → 自检 → 渲染 → 等预先登记放行（/root/d3s_go）→ GPU0 评测 → 判读 → 还原（§59）。
set -u
cd /root
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
export LIBERO_ROOT=/root/openvla-oft/LIBERO
bail() { echo "$1；还原"; python -c "import libero_swap; libero_swap.restore()"; python count_prims.py 2>&1 | grep -E "资产状态"; exit 1; }

bash /root/run_d3s_build.sh > /root/d3s_build.log 2>&1
grep -q "D3s 构建完成" /root/d3s_build.log || bail "构建未完成，不启动评测"
NF=$(sed -n '/4\/6 加载自检/,/5\/6 摆放核验/p' /root/d3s_build.log \
     | grep -E "^\s+(OK|FAIL)" | grep -v wine_bottle_red_main | grep -c FAIL)
NOK=$(sed -n '/4\/6 加载自检/,/5\/6 摆放核验/p' /root/d3s_build.log | grep -cE "^\s+OK")
[ "$NOK" -lt 10 ] && bail "加载自检段没读到结果（OK 只有 $NOK 行）"
[ "$NF" != "0" ] && bail "加载自检失败 $NF 个"
grep -q "在原包围盒内: \*\*否" /root/d3s_build.log && bail "有件出了原包围盒"

echo "构建通过，等预先登记放行（/root/d3s_go）"
for i in $(seq 1 240); do [ -f /root/d3s_go ] && break; sleep 30; done
[ -f /root/d3s_go ] || bail "2 小时未放行"
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
[ "$FREE" -lt 20000 ] && bail "GPU0 空闲 ${FREE} MiB < 20000，不启动"

STAMP=$(date +%Y%m%d_%H%M%S); LOG=/root/m2_d3s_$STAMP.log
echo "评测日志: $LOG（GPU0，空闲 ${FREE} MiB）"
sed 's/CUDA_VISIBLE_DEVICES=1/CUDA_VISIBLE_DEVICES=0/g' /root/m2_c11_inner.sh > /root/m2_d3s_inner.sh
bash /root/m2_d3s_inner.sh > "$LOG" 2>&1 < /dev/null
sleep 5
conda activate openvla-oft-mj313
python d3s_verdict.py
echo
echo "=== 还原 ==="
python -c "import libero_swap; libero_swap.restore()"
python count_prims.py 2>&1 | grep -E "资产状态"
echo "=== D3s 全流程完成 ==="
