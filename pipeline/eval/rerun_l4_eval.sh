#!/usr/bin/env bash
# L4@384 closed-loop evaluation driver: run one checkpoint N times and validate
# each rep before it counts.
#
# This is the script that produced every number in docs/05. It is generic over
# the checkpoint (CKPT=), so the same protocol measures the baseline, the
# reverted-surgery candidate, and the frozen-UNet control.
#
# Why every rep gets validated instead of trusted
#   A dead or crashed rep still leaves plausible-looking output on disk. Measured:
#   a frozen-UNet checkpoint raised "Flow policy produced non-finite actions at
#   control call 0" and exited in 49s (a healthy rep takes ~175s) -- and without
#   the artefact check the batch would have silently averaged over whatever was
#   left. Each rep must present its own .done marker, a parseable json, the
#   expected trial count, and the checkpoint digest we actually asked for.
#
# Why the exit code is not the validity signal
#   run_success_attribution_ladder.sh exits 1 whenever fewer than two rungs ran,
#   because its purpose is PAIRED attribution. A single-rung L4 run therefore
#   always returns 1 -- measured, rep1 exited 1 while printing "[L4] OK" and a
#   complete 164/384 result. Validate the artefact, not rc.
#
# Protocol fields are copied verbatim from the reference run's own log header,
# not reconstructed from memory:
#   libero_spatial/task0  worlds=384  steps=220  seed=0 (model 0)
#   con=1024 jac=1600  obs=fresh  rungs=L4
set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/openvla-oft}"
FLOW_REPO="${FLOW_REPO:-/root/flow_matching}"
PY="${RUNTIME_PYTHON:-/root/miniconda3/envs/flowmatch-qwen/bin/python}"
CKPT="${CKPT:-$FLOW_REPO/checkpoints/libero/unet_qwen/cp-qwen_lora-1400.pth}"
OUT="${OUT:-/root/mujoco_warp_artifacts/l4_eval_$(date +%Y%m%d_%H%M%S)}"
REPS="${REPS:-5}"
DEV="${DEV:-cuda:1}"

mkdir -p "$OUT"
LOG="$OUT/driver.log"
log() { echo "[$(date -u +%F' '%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { echo "[$(date -u +%F' '%H:%M:%S)] FATAL: $*" | tee -a "$LOG" >&2; exit 1; }

# One instance per output dir, and REFUSE rather than "clean up and proceed":
# two benches sharing a ROS/CUDA domain once produced byte-identical results
# from what were supposed to be different runs.
exec 9>"$OUT/.lock"
flock -n 9 || die "another instance holds $OUT/.lock"

[[ -f "$CKPT" ]] || die "checkpoint missing: $CKPT"

# run_success_attribution_ladder.sh sets NO environment of its own -- it inherits
# the caller's. From a bare shell it fails with `ModuleNotFoundError: No module
# named 'libero'` about ten seconds in, and the first version of this driver
# cheerfully repeated that failure five times. Set it explicitly, then prove it
# works ONCE before spending reps on it.
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYTHONPATH="$PROJECT_ROOT/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_ROOT="${LIBERO_ROOT:-$PROJECT_ROOT/LIBERO}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -c "import libero.libero, mujoco, torch" 2>/dev/null \
  || die "preflight import failed (libero/mujoco/torch) under $PY with PYTHONPATH=$PYTHONPATH"

SHA=$(sha256sum "$CKPT" | awk '{print $1}')
log "=== L4@384 evaluation ==="
log "checkpoint : $CKPT"
log "sha256     : $SHA"
log "device     : $DEV   reps: $REPS"
log "output     : $OUT"

# Conditions live next to the data: a number without its conditions is not a result.
{
  echo "checkpoint      = $CKPT"
  echo "checkpoint_sha  = $SHA"
  echo "device          = $DEV"
  echo "reps            = $REPS"
  echo "suite/task      = libero_spatial/0"
  echo "num_worlds      = 384"
  echo "max_steps       = 220"
  echo "seed/model_seed = 0 / 0"
  echo "con/jac         = 1024 / 1600"
  echo "obs_convention  = fresh"
  echo "rungs           = L4"
  for f in run_success_attribution_ladder.sh warp_vec_env.py warp_flow_observation.py \
           flow_mjwarp_frozen_eval.py; do
    [[ -f "$PROJECT_ROOT/scripts/$f" ]] && \
      echo "sha_$f = $(sha256sum "$PROJECT_ROOT/scripts/$f" | awk '{print $1}')"
  done
} > "$OUT/CONDITIONS.txt"

FAILED_EARLY=0
for i in $(seq 1 "$REPS"); do
  D="$OUT/rep$i"
  if [[ -f "$D/L4.json" ]]; then log "rep$i already present, skipping"; continue; fi
  log "--- rep $i/$REPS ---"
  CHECKPOINT="$CKPT" \
  OUT_ROOT="$D" \
  RUNGS="L4" \
  SUITE=libero_spatial TASK_ID=0 \
  NUM_WORLDS=384 MAX_EPISODE_STEPS=220 \
  SEED=0 MODEL_SEED=0 CON=1024 JAC=1600 \
  OBS_CONVENTION=fresh \
  DEVICE="$DEV" \
  FLOW_REPO="$FLOW_REPO" RUNTIME_PYTHON="$PY" PROJECT_ROOT="$PROJECT_ROOT" \
    bash "$PROJECT_ROOT/scripts/run_success_attribution_ladder.sh" \
      > "$OUT/rep$i.log" 2>&1
  RC=$?

  VERDICT=$("$PY" - "$D" "$SHA" <<'PYV'
import json, os, sys
d, want_sha = sys.argv[1], sys.argv[2]
if not os.path.isfile(os.path.join(d, "L4.done")):
    print("FAIL no L4.done marker"); raise SystemExit(0)
try:
    j = json.load(open(os.path.join(d, "L4.json")))
except Exception as exc:
    print(f"FAIL unreadable L4.json: {exc!r}"); raise SystemExit(0)
fr = os.path.join(d, "failed_rungs.txt")
if os.path.isfile(fr) and open(fr).read().strip():
    print(f"FAIL failed_rungs.txt: {open(fr).read().strip()}"); raise SystemExit(0)
if j.get("official_trials") != 384:
    print(f"FAIL official_trials={j.get('official_trials')} != 384"); raise SystemExit(0)
if j.get("source_checkpoint_sha256") != want_sha:
    print(f"FAIL checkpoint sha mismatch: {j.get('source_checkpoint_sha256', '')[:12]}")
    raise SystemExit(0)
print(f"OK {j['official_successes']}/{j['official_trials']} "
      f"sha={j['source_checkpoint_sha256'][:12]}")
PYV
)
  if [[ "$VERDICT" != OK* ]]; then
    log "rep$i INVALID (rc=$RC): $VERDICT"
    touch "$OUT/INVALID_rep$i"
    FAILED_EARLY=$(( FAILED_EARLY + 1 ))
    # Repeating an identical setup failure for every rep wastes the window and
    # buries the cause in identical logs -- but "rep1 failed" alone is NOT proof
    # of a setup problem. Measured 2026-08-04: a frozen-UNet checkpoint failed
    # rep1 with a non-finite-action error, which is a MODEL property, and an
    # earlier version of this rule aborted the whole batch while insisting it was
    # a setup problem. Require the first TWO to fail: a setup error fails every
    # time, an intermittent model failure usually does not.
    if (( i <= 2 && FAILED_EARLY >= 2 )); then
      die "the first two reps both produced no valid result -- treating this as a
       setup problem rather than flakiness. See $OUT/rep1.log and $OUT/rep2.log"
    fi
    continue
  fi
  log "rep$i -> $VERDICT"
done

log "=== summary ==="
"$PY" - "$OUT" <<'PYS'
import glob, json, statistics, sys
vals = [json.load(open(f))["official_successes"]
        for f in sorted(glob.glob(f"{sys.argv[1]}/rep*/L4.json"))]
invalid = len(glob.glob(f"{sys.argv[1]}/INVALID_rep*"))
if not vals:
    print("no valid reps"); raise SystemExit(0)
print(f"valid k={len(vals)}: {sorted(vals)}")
print(f"  median {statistics.median(vals)}  mean {statistics.mean(vals):.1f} "
      f"({statistics.mean(vals) / 384 * 100:.1f}%)  range {min(vals)}~{max(vals)}")
if invalid:
    # Never let a discarded rep vanish from the summary: dropping failures and
    # reporting only the survivors biases the estimate upward, and the resulting
    # table looks entirely normal.
    print(f"  !! {invalid} rep(s) DISCARDED as invalid -- this estimate is "
          f"survivorship-biased upward; report the discard count alongside it")
PYS
log "done"
