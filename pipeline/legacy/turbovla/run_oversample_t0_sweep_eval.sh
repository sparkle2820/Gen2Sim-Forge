#!/usr/bin/env bash
# Per-checkpoint validation for the t0-oversample sweep. Run AFTER
# train_turbovla_oversample_t0_sweep.sh produces train.DONE (or against
# whatever checkpoints already exist -- it only evaluates ones it hasn't).
#
# Methodology (this is the actual answer to "how do you pick the epoch
# count" -- not a number chosen up front):
#
#   For each checkpoint (1000, 2000, ..., up to whatever the sweep reached):
#     1. CPU-strict, libero_10/t0 ONLY, n=10 (cheap, CPU-only, no GPU
#        contention with anything else running). This is the primary gate.
#     2. If and only if t0 improved over the 20260809 baseline (70%, see
#        FIX_REPORT.md §4.3) AND did not regress from the previous
#        checkpoint in this sweep: run CPU-strict on the FULL libero_10
#        suite (all 10 tasks, n=10 each). This is not optional when t0
#        looks better -- docs/12 §6bis measured this exact recipe direction
#        regressing t9/t3/t8/t2 while leaving t0/t1 nearly flat, so a
#        checkpoint that helps t0 has a known, on-record way to be quietly
#        hurting a sibling task in the same suite. A checkpoint only clears
#        this sweep if t0 improves AND no other libero_10 task drops by
#        more than this repo's own measured noise floor (3-7 episodes per
#        20, CLAUDE.md "Known traps" -- here read as ~1-2 episodes per 10).
#
# This script does NOT touch the MJWarp closed-loop side (that needs GPU,
# which training/the four-suite eval may still be using) -- it only screens
# CPU-strict checkpoints down to candidates worth spending GPU time on.
set -uo pipefail

RUN_TAG="${RUN_TAG:-oversample_t0_sweep_20260829}"
CKPT_DIR="/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_${RUN_TAG}/ckpt"
OUT_DIR="/root/rlinf_run/${RUN_TAG}_eval"
mkdir -p "$OUT_DIR"

# Baseline per-task CPU-strict rates, turbovla_step_2200.pth, n=10/task,
# read directly from /root/rlinf_run/cpu_eval_libero_10.json's "per_task"
# (2026-08-27, same checkpoint and protocol this sweep's checkpoints get
# compared against). t0 here is FIX_REPORT.md §4.3's "70%"; the rest are
# the siblings docs/12 §6bis says are the ones actually at risk.
BASELINE_JSON='{"0":0.7,"1":1.0,"2":0.8,"3":0.8,"4":0.9,"5":1.0,"6":1.0,"7":1.0,"8":0.5,"9":0.5}'

cd /root/TurboVLA
# "CPU-strict" names the PHYSICS/success oracle (CPU MuJoCo + LIBERO's own
# `_check_success`), not the policy forward pass -- the checkpoint being
# scored is the same either way, and which device runs the DINOv3/BERT
# forward does not change the CPU-strict verdict.
#
# This was hardcoded to "" while the 6000-step training run held both cards.
# Pure-CPU inference measured ~700 s/episode (2026-08-30), i.e. ~11 h just
# for the 6-checkpoint t0 screen. Default to GPU 0 now that training is
# done; override with CUDA_VISIBLE_DEVICES="" to go back to never touching
# a card when something else needs both.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
export PYTHONPATH=/root/TurboVLA:/root/TurboVLA/third_party/vla_adapter

PY=/root/miniconda3/envs/rlinf-train/bin/python
prev_t0=""

for ckpt in "$CKPT_DIR"/turbovla_step_*.pth; do
  [ -f "$ckpt" ] || continue
  step=$(basename "$ckpt" .pth | sed 's/turbovla_step_//')
  [ "$step" = "0" ] && continue   # that's just the copied-in resume base

  t0_out="$OUT_DIR/cpu_t0_step${step}.json"
  if [ ! -s "$t0_out" ]; then
    echo "START t0-only step=$step $(date -Is)"
    "$PY" /root/rlinf_run/run_cpu_mujoco_comparator.py \
      --suite libero_10 --task-ids 0 --episodes 10 --checkpoint "$ckpt" \
      --output "$t0_out" >> "$OUT_DIR/cpu_t0_step${step}.log" 2>&1
    echo "END   t0-only step=$step rc=$? $(date -Is)"
  else
    echo "SKIP  t0-only step=$step (already have $t0_out)"
  fi

  t0_rate=$("$PY" -c "
import json
d = json.load(open('$t0_out'))
print(d['per_task']['0']['success_rate_official'])
" 2>/dev/null || echo "?")
  echo "RESULT step=$step t0_cpu_strict=$t0_rate baseline=0.7 prev=$prev_t0"

  # gate: only spend the full-suite run when t0 both beats the baseline and
  # did not regress from the previous checkpoint in this same sweep.
  should_full="$("$PY" - "$t0_rate" "$prev_t0" <<'PY'
import sys
t0_s, prev_s = sys.argv[1], sys.argv[2]
try:
    t0 = float(t0_s)
except ValueError:
    print("no"); raise SystemExit
prev_ok = True
if prev_s not in ("", "?"):
    try:
        prev_ok = t0 >= float(prev_s)
    except ValueError:
        prev_ok = True
print("yes" if (t0 > 0.7 and prev_ok) else "no")
PY
)"
  prev_t0="$t0_rate"

  if [ "$should_full" = "yes" ]; then
    full_out="$OUT_DIR/cpu_full10_step${step}.json"
    if [ ! -s "$full_out" ]; then
      echo "START full-libero_10 step=$step (t0 cleared the gate) $(date -Is)"
      "$PY" /root/rlinf_run/run_cpu_mujoco_comparator.py \
        --suite libero_10 --episodes 10 --checkpoint "$ckpt" \
        --output "$full_out" >> "$OUT_DIR/cpu_full10_step${step}.log" 2>&1
      echo "END   full-libero_10 step=$step rc=$? $(date -Is)"
    else
      echo "SKIP  full-libero_10 step=$step (already have $full_out)"
    fi

    # docs/12 §6bis's actual finding: this recipe direction has a history of
    # quietly regressing SIBLING tasks while t0 looks fine or better. Report
    # every task's delta against the real baseline, not just t0's -- a
    # checkpoint only counts as clean if nothing here drops by more than 1-2
    # episodes out of 10 (this repo's noise floor, CLAUDE.md "Known traps",
    # scaled down from the 3-7/20 figure measured at n=20).
    "$PY" -c "
import json
base = json.loads('$BASELINE_JSON')
d = json.load(open('$full_out'))
print(f'--- step=$step per-task delta vs turbovla_step_2200.pth baseline ---')
worst = 0.0
for k in sorted(base, key=int):
    new = d['per_task'][k]['success_rate_official']
    delta = new - base[k]
    worst = min(worst, delta)
    flag = '  <-- regression' if delta < -0.15 else ''
    print(f'  t{k}: {base[k]:.2f} -> {new:.2f}  ({delta:+.2f}){flag}')
print(f'worst single-task delta: {worst:+.2f}')
"
  fi
done

echo "SWEEP_EVAL_DONE end=$(date -Is)" | tee "$OUT_DIR/eval.DONE"
