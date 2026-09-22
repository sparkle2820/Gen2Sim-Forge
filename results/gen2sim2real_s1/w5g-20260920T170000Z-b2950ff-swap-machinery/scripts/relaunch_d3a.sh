#!/bin/bash
set -u
# 已知既有缺陷：wine_bottle_red_main.xml 引用的 template.png 在**备份里也不存在**，
# 且该 XML 不被任何 bddl/场景引用（LIBERO 只注册 wine_bottle -> wine_bottle.xml），
# 基线/C2/C6/C11 均在该缺陷下完成 30/30。守卫第一版为此误杀了 D3a 评测。
echo "=== 加载自检（排除已知孤儿 XML）==="
sed -n '/4\/4 加载自检/,/D3a 构建完成/p' /root/d3a_build.log \
  | grep -E "^\s+(OK|FAIL)" | grep -v "wine_bottle_red_main" | grep -c "FAIL" > /tmp/nfail
NF=$(cat /tmp/nfail)
echo "排除孤儿后失败数: $NF"
[ "$NF" != "0" ] && { echo "仍有失败，不启动"; exit 1; }
pkill -f run_libero_eval 2>/dev/null; sleep 3
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=/root/m2_d3a_$STAMP.log
echo "log: $LOG"
cp /root/m2_c11_inner.sh /root/m2_d3a_inner.sh
setsid bash /root/m2_d3a_inner.sh > "$LOG" 2>&1 < /dev/null &
echo "$LOG" > /root/m2_latest_log
sleep 70
ps -eo pid,args | grep -F run_libero_eval | grep -v grep | head -1 || echo "（进程未起）"
pgrep -f "[d]3a_chain.sh" >/dev/null && echo "判读链仍在位，会自动接上" || echo "**判读链不在，需重挂**"
