#!/bin/bash
# 守卫：构建一结束就查加载自检，失败则掐掉评测，避免白跑 22 分钟。
set -u
until grep -q "D3a 构建完成" /root/d3a_build.log 2>/dev/null; do sleep 10; done
echo "=== 构建已结束，检查自检结果 ==="
sed -n '/4\/4 加载自检/,/D3a 构建完成/p' /root/d3a_build.log | grep -viE "^\s*$"
if sed -n '/4\/4 加载自检/,/D3a 构建完成/p' /root/d3a_build.log | grep -qiE "Traceback|失败|bad|FAIL|Error"; then
  echo "**加载自检失败，掐掉评测**"
  pkill -f run_libero_eval 2>/dev/null
  pkill -f run_d3a.sh 2>/dev/null
  exit 1
fi
echo "自检通过，放行评测"
