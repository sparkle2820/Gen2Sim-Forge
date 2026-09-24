#!/bin/bash
# 依次跑 D3t 与 D3s（资产目录是全局的，不能并行）；两者各自构建、放行、评测、还原（§59）。
bash /root/d3t_chain.sh > /root/d3t_chain.log 2>&1
grep -q "D3t 全流程完成" /root/d3t_chain.log || { echo "D3t 未完成，D3s 不启动"; tail -5 /root/d3t_chain.log; exit 1; }
bash /root/d3s_chain.sh > /root/d3s_chain.log 2>&1
tail -3 /root/d3s_chain.log
