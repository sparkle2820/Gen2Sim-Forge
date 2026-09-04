#!/usr/bin/env bash
# 修复验证：libero_10 在 Newton 求解器下重跑，与已测的 CG 成绩逐任务配对。
#
# ⚠️ 【已撤回，2026-08-28】下面这段病因是错的，保留原文是因为它已被别处引用：
#
# ~~病因（2026-08-26 实测）：MJWarp 批次里的 world 不独立。同任务、同初始状态、~~
# ~~同 checkpoint，只把另一个无关 world 放进同一批次，成败就会翻转。对应上游~~
# ~~mujoco_warp#1500：稀疏求解器把提前收敛的 world 的 `qfrc_constraint` 清零且不~~
# ~~回填，影响 CG/PGS/elliptic/compact，**Newton 不受影响**。~~
# ~~已有的一次同批次对照：CG 下 task2 失败 / task6 成功；换 Newton 后两个都成功。~~
#
# 两处错误，都是 CLAUDE.md「Known traps」里点名的：
#   1. mujoco_warp#1500 的修复**已经在**装机的 3.10.0.2 的 solver.py 里，引用一个
#      已修复的 issue 当病因，一分钟就能核实，当时没核实。
#   2. 「换个无关 world 就翻转」是 n=1 的结果翻转，不是机制证据。528 步接触密集
#      操作本身是混沌的，改 batch size 都会经 cuBLAS 归约顺序扰动结果；实测噪声
#      底是每任务 20 局里的 3–7 局。
# 详见 memory `mjwarp-batch-world-coupling`（完整的归因错误记录）。
#
# 脚本本身（Newton vs CG 的逐任务配对重跑）仍然是有效的对照设计，产出的成绩见
# `docs/18-四套成绩与求解器保真度.md`；只是它回答的是「换求解器成绩差多少」，
# 不是「病因是不是批内耦合」。
#
# 等主评测收尾再启动：两条臂各约 12.6 GiB/卡，抢在一起会把显存打到 96%，
# 之前已经因此卡死过一次诊断实验。
set -uo pipefail
RUNTIME=/root/rlinf_run
WAIT_FOR="$RUNTIME/four_suite_table_base.DONE"

waited=0
while [ ! -f "$WAIT_FOR" ]; do
  sleep 120; waited=$((waited + 120))
  [ "$waited" -gt 43200 ] && { echo "等待主评测超过 12h，放弃" >&2; exit 3; }
done
echo "主评测已结束（$(cat "$WAIT_FOR")），开始 Newton 修复验证 $(date -Is)"

for tag in r1 r2; do
  echo "START libero_10 newton $tag $(date -Is)"
  RLINF_EVAL_SOLVER=newton "$RUNTIME/run_suite_eval.sh" libero_10 "$tag" base
  echo "END   libero_10 newton $tag rc=$? $(date -Is)"
done
printf 'NEWTON_VALIDATION_DONE end=%s\n' "$(date -Is)" > "$RUNTIME/newton_validation.DONE"
