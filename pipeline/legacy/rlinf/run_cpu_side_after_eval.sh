#!/usr/bin/env bash
# 主评测结束后自动补齐 CPU MuJoCo 对照侧，凑成完整的四套对比表。
#
# 为什么要等：CPU 侧的物理与渲染在 CPU 上，但 TurboVLA 前向仍占显存，而四套
# MJWarp 评测正把两张卡各用到 ~12.6 GiB。等它让出 GPU 再跑，避免为了赶时间
# 把一个十几小时的跑弄崩。
#
# libero_spatial 已有上游发布口径的成绩（460/500 = 92.0%，50 trials、seed 7），
# 但那是 50 episode 口径；这里四套统一按 20 episode 重跑，才能和 MJWarp 侧
# 逐 episode 配对（两侧都按索引顺序取初始状态 0..19）。
set -uo pipefail

RUNTIME=/root/rlinf_run
# 必须和 run_four_suite_table.sh 的 LABEL 规则一致（ARM_SOLVER），否则等的是一个
# 永远不会出现的文件名——之前硬编码 "base"，在 solver 进文件名之后这个等待条件
# 就再也等不到了，会白等 24h 然后放弃。
ARM="${RLINF_TABLE_ARM:-base}"
SOLVER="${RLINF_EVAL_SOLVER:-newton}"
LABEL="${RLINF_TABLE_LABEL:-${ARM}_${SOLVER}}"
WAIT_FOR="$RUNTIME/four_suite_table_${LABEL}.DONE"
SUITES=(libero_spatial libero_object libero_goal libero_10)
EPISODES="${CPU_SIDE_EPISODES:-20}"

# 等主评测收尾；不主动去 kill 任何东西，只是等。
waited=0
while [ ! -f "$WAIT_FOR" ]; do
  sleep 300
  waited=$((waited + 300))
  if [ "$waited" -gt 86400 ]; then
    echo "等待主评测超过 24h，放弃自动接续" >&2
    exit 3
  fi
done
echo "主评测已结束（$(cat "$WAIT_FOR")），开始 CPU 对照侧 $(date -Is)"

overall=0
for suite in "${SUITES[@]}"; do
  out="$RUNTIME/cpu_eval_${suite}.json"
  if [ -s "$out" ]; then
    echo "SKIP  $suite（已有结果）"
    continue
  fi
  echo "START $suite $(date -Is)"
  cd /root/TurboVLA || exit 2
  env CUDA_VISIBLE_DEVICES=0 LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa \
      PYTHONPATH=/root/TurboVLA:/root/TurboVLA/third_party/vla_adapter \
      /root/miniconda3/envs/rlinf-train/bin/python "$RUNTIME/run_cpu_mujoco_comparator.py" \
      --suite "$suite" --episodes "$EPISODES" --output "$out" \
      >> "$RUNTIME/cpu_eval_${suite}.log" 2>&1
  rc=$?
  echo "END   $suite rc=$rc $(date -Is)"
  # 一套失败不拖累其余；失败照实记录，绝不折算成 0%
  [ "$rc" -eq 0 ] || overall=1
done

printf 'CPU_SIDE_DONE overall_rc=%s end=%s\n' "$overall" "$(date -Is)" \
  > "$RUNTIME/cpu_side.DONE"
echo "CPU 对照侧完成 overall_rc=$overall"
exit "$overall"
