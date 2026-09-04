#!/usr/bin/env bash
# Does the co-adaptation gain generalise beyond libero_spatial/task0?
#
# The whole 43.3% -> 78.3% result rests on ONE task.  The recipe trained on all
# 40 tasks (338,575 frames, 4 suites), so evaluating elsewhere is legitimate --
# but it has never been done, and "we validated one task" is not "it works".
#
# Paired design: same task, same seed, same horizon, only the checkpoint differs.
# Horizons are per suite and taken from the cp1400 CPU strict runs, not guessed:
#   spatial 220 | object 280 | goal 300
#
# Process discipline (CLAUDE.md section 4): never `pkill -f <pattern>` -- that
# also matches the shell issuing it.  Each lane tracks its own child PID and
# kills only that.
set -uo pipefail

S=$PROJECT_ROOT/scripts
FLOW=$FLOW_REPO
K_BASE="$FLOW/checkpoints/libero/unet_qwen/cp-qwen_lora-1400.pth"
K_COAD=<artifacts-root>/surgery_sweep/revert_unet_epoch000.pth
ROOT=<artifacts-root>/crosstask_20260808
PY=$RUNTIME_PYTHON
REPS="${REPS:-3}"

# Two guards, both learned the hard way (CLAUDE.md section 4c):
#
# 1. flock. Launching a second batch while the first is alive puts both on the
#    same output tree; the evidence here was `coad` appearing before `base` in a
#    log whose loop runs `for tag in base coad`.  Refuse to start, never
#    "clean up and proceed".
# 2. The stale-process check runs BEFORE any cleanup and only REPORTS.  Cleaning
#    first would consume exactly the condition the check exists to find.
exec 9>/var/lock/crosstask.lock
flock -n 9 || { echo "another batch holds the lock -- refusing to start"; exit 3; }

STALE=$(ps -eo pid,args | awk '/run_success_attribution_ladder|flow_mjwarp_frozen_eval/ && !/awk/ {print $1}')
if [[ -n "$STALE" ]]; then
  echo "stale runner processes still alive: $STALE"
  echo "kill them by PID and re-run; this script will not kill what it did not start"
  exit 2
fi

PYTHONPATH=$PROJECT_ROOT/LIBERO MUJOCO_GL=osmesa "$PY" -c \
  "import libero, mujoco, torch, mujoco_warp" \
  || { echo "preflight import failed -- fix the env before burning 30 slots"; exit 2; }

mkdir -p "$ROOT"
cat > "$ROOT/CONDITIONS.txt" <<EOF
question   does the co-adaptation gain hold outside libero_spatial/task0?
baseline   $K_BASE
candidate  $K_COAD
design     paired: same task/seed/horizon, checkpoint is the only variable
worlds     384
reps       $REPS
horizons   spatial 220 | object 280 | goal 300  (from cp1400 CPU strict, not guessed)
adjudicator official LIBERO _check_success (CPU), same as every other number here
started    $(date -u +%FT%TZ)
EOF

run_lane() {                      # $1=gpu  $2=lane-name  $3...=SUITE:TASK:STEPS
  local gpu="$1" lane="$2"; shift 2
  local log="$ROOT/lane_${lane}.log"
  echo "[lane $lane] gpu=$gpu specs: $*" > "$log"
  for spec in "$@"; do
    IFS=: read -r suite task steps <<<"$spec"
    for tag in base coad; do
      local ck; [[ "$tag" == base ]] && ck="$K_BASE" || ck="$K_COAD"
      for r in $(seq 1 "$REPS"); do
        local out="$ROOT/${suite}_t${task}/${tag}/rep${r}"
        [[ -f "$out/L4.json" ]] && { echo "[skip] $out" >>"$log"; continue; }
        mkdir -p "$out"
        local t0=$(date +%s)
        CHECKPOINT="$ck" OUT_ROOT="$out" RUNGS="L4" \
        SUITE="$suite" TASK_ID="$task" NUM_WORLDS=384 MAX_EPISODE_STEPS="$steps" \
        SEED="$r" MODEL_SEED=0 CON=1024 JAC=1600 OBS_CONVENTION=fresh \
        DEVICE=cuda:0 CUDA_VISIBLE_DEVICES="$gpu" \
        MUJOCO_GL=osmesa LIBERO_ROOT=$PROJECT_ROOT/LIBERO \
        PYTHONPATH=$PROJECT_ROOT/LIBERO \
        FLOW_REPO="$FLOW" RUNTIME_PYTHON="$PY" PROJECT_ROOT=$PROJECT_ROOT \
          bash "$S/run_success_attribution_ladder.sh" >"$out/run.log" 2>&1 &
        local pid=$!
        wait "$pid"; local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        if [[ ! -f "$out/L4.json" ]]; then
          # A run that dies still leaves a plausible-looking directory. Mark it.
          echo "[INVALID] $suite t$task $tag rep$r rc=$rc ${dt}s -- no L4.json" >>"$log"
          touch "$out/INVALID"
        else
          local n=$("$PY" -c "import json;print(json.load(open('$out/L4.json'))['official_successes'])" 2>/dev/null)
          echo "[ok] $suite t$task $tag rep$r = $n/384 (${dt}s)" >>"$log"
        fi
      done
    done
  done
  echo "[lane $lane] DONE $(date -u +%FT%TZ)" >>"$log"
}

# Task choice is constrained twice over, both by our harness, not the benchmark:
#   (a) warp_libero_reward.py implements exactly ONE LIBERO goal predicate --
#       `on` with 3 terms.  libero_object is 10/10 `In` -> entirely unrunnable.
#   (b) both terms must resolve to a BODY.  libero_goal mostly targets regions
#       (`flat_stove_1_cook_region`) -> KeyError: no body for object.
# What survives both is libero_spatial, where the goal is object-on-object.
# So this is a WITHIN-SUITE generalisation test; cross-suite is not currently
# measurable.  See docs/10.
run_lane 0 A libero_spatial:1:220 libero_spatial:2:220 libero_spatial:3:220 &
LANE_A=$!
run_lane 1 B libero_spatial:6:220 libero_spatial:8:220 libero_spatial:9:220 &
LANE_B=$!
wait "$LANE_A" "$LANE_B"
echo "ALLDONE $(date -u +%FT%TZ)" > "$ROOT/ALLDONE"
