#!/usr/bin/env bash
# The four-suite MJWarp pipeline table: 4 suites x 10 tasks x 20 episodes = 800
# episodes, run TWICE.
#
# Twice because the noise floor was measured, not assumed: two identical-config
# repeats of the libero_10 evaluation (same checkpoint, seed, solver, clamp)
# differed by up to 5 episodes on one task and +1.00 pp overall.  A single pass
# therefore cannot distinguish a real suite difference from that jitter.
#
# Pass order is r1 over all four suites, then r2, so that an interruption still
# leaves one complete 800-episode pass rather than two half-passes.
set -uo pipefail

RUNTIME=/root/rlinf_run
ARM="${RLINF_TABLE_ARM:-base}"
SOLVER="${RLINF_EVAL_SOLVER:-newton}"
SUITES=(libero_spatial libero_object libero_goal libero_10)
# tag 必须可换：质量修复前的 r1/r2 是对照基线，重测若沿用同名会把它们覆盖掉。
read -r -a TAGS <<< "${RLINF_TABLE_TAGS:-r1 r2}"
LABEL="${RLINF_TABLE_LABEL:-${ARM}_${SOLVER}}"
SUMMARY="$RUNTIME/four_suite_table_${LABEL}.progress"

: > "$SUMMARY"
echo "### four-suite table arm=$ARM label=$LABEL tags=${TAGS[*]} start=$(date -Is)" \
  | tee -a "$SUMMARY"
echo "### CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" | tee -a "$SUMMARY"

overall=0
for tag in "${TAGS[@]}"; do
  for suite in "${SUITES[@]}"; do
    stem="suite_eval_${suite}_${ARM}_${SOLVER}_${tag}"
    if [ -s "$RUNTIME/$stem.json" ]; then
      echo "SKIP  $suite $tag (result already present)" | tee -a "$SUMMARY"
      continue
    fi
    echo "START $suite $tag $(date -Is)" | tee -a "$SUMMARY"
    RLINF_EVAL_SOLVER="$SOLVER" \
      "$RUNTIME/run_suite_eval.sh" "$suite" "$tag" "$ARM"
    rc=$?
    echo "END   $suite $tag rc=$rc $(date -Is) $(cat "$RUNTIME/$stem.DONE" 2>/dev/null)" \
      | tee -a "$SUMMARY"
    # Keep going after a failure: one bad suite must not cost the other seven
    # runs.  The failure is recorded and reported, never folded into the table.
    [ "$rc" -eq 0 ] || overall=1
  done
done

echo "### four-suite table arm=$ARM label=$LABEL end=$(date -Is) overall_rc=$overall" \
  | tee -a "$SUMMARY"
printf 'FOUR_SUITE_TABLE overall_rc=%s end=%s\n' "$overall" "$(date -Is)" \
  > "$RUNTIME/four_suite_table_${LABEL}.DONE"
exit "$overall"
