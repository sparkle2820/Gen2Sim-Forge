#!/bin/bash
# D3h 重跑（§55 程序修订）：GPU1 被 Robbyant 评测占用，改用 GPU0。构建脚本与第一次相同。
set -u
cd /root
bash /root/run_d3h_build.sh > /root/d3h_build.log 2>&1
grep -q "D3h 构建完成" /root/d3h_build.log || { echo "构建未完成，不启动评测"; tail -8 /root/d3h_build.log; exit 1; }
NF=$(sed -n '/4\/5 加载自检/,/5\/5 摆放核验/p' /root/d3h_build.log \
     | grep -E "^\s+(OK|FAIL)" | grep -v wine_bottle_red_main | grep -c FAIL)
[ "$NF" != "0" ] && { echo "加载自检失败 $NF 个，不启动评测"; python -c "import libero_swap; libero_swap.restore()"; exit 1; }
grep -q "在原包围盒内: \*\*否" /root/d3h_build.log && { echo "有件出了原包围盒"; python -c "import libero_swap; libero_swap.restore()"; exit 1; }
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
[ "$FREE" -lt 20000 ] && { echo "GPU0 空闲 ${FREE} MiB < 20000，不启动；还原"; source /root/miniconda3/etc/profile.d/conda.sh; conda activate openvla-oft-mj313; python -c "import libero_swap; libero_swap.restore()"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M%S); LOG=/root/m2_d3h_$STAMP.log
echo "评测日志: $LOG（GPU0，空闲 ${FREE} MiB）"
sed 's/CUDA_VISIBLE_DEVICES=1/CUDA_VISIBLE_DEVICES=0/g' /root/m2_c11_inner.sh > /root/m2_d3h_inner.sh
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
