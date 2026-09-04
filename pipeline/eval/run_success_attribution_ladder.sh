#!/usr/bin/env bash
# Success-rate attribution ladder for the frozen Flow+MJWarp closed loop.
#
# Problem
#   frozen MJWarp  27/50 = 54%   [95% Wilson 40.4, 67.0]
#   official CPU   43/50 = 86%   [95% Wilson 73.8, 93.0]
#   expert replay through the SAME MJWarp physics + torque OSC: 40/40 official gate.
#
# The expert gate is open loop and never reads an observation, so it cannot exonerate
# the observation path.  Nothing published so far isolates a single cause: the two
# numbers above differ in the runner, the controller, the physics engine AND the
# renderer simultaneously.
#
# This ladder changes exactly ONE factor per rung, on the SAME init states with the
# SAME seed, so adjacent rungs are paired and attributable:
#
#   L0  official   LIBERO eval loop  + CPU physics + CPU render + robosuite OSC_POSE
#   L1  our runner + CPU physics + CPU render + robosuite OSC_POSE   -> runner/chunking
#   L2  our runner + CPU physics + CPU render + our torque OSC       -> controller
#   L3  our runner + MJWarp physics + CPU-fresh render               -> physics engine
#   L4  our runner + MJWarp physics + MJWarp render                  -> renderer
#
# Rungs are compared with attribution_stats.py (paired McNemar, exact binomial).
# Per-rung deltas move only a few episodes and their unpaired Wilson intervals overlap
# badly, which is why pairing is mandatory here rather than nice to have.
#
# IMPORTANT ordering caveat, established by audit_observation_parity.py on CPU alone:
#   The official eval feeds STALE observations (derived quantities lag the reported
#   state by one integration).  CpuMujocoFlowImages emits FRESH ones -- a bare
#   sim.forward() moves the agentview image by up to 35/255 and the wrist by 48/255
#   with max|qpos delta| = 0.  So L3's "CPU render" is FRESH, not the official
#   distribution.  Run OBS_CONVENTION=stale to add the matching L3s/L4s rungs and
#   separate "stale vs fresh" from "CPU vs MJWarp".
#
# No hardcoded host, /root path, or GPU index: everything is env-overridable.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$HERE/.." && pwd)}"

: "${CHECKPOINT:?set CHECKPOINT to the frozen flow checkpoint .pth}"
FLOW_REPO="${FLOW_REPO:-$HOME/flow_matching}"
RUNTIME_PYTHON="${RUNTIME_PYTHON:-python3}"
OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/runs_attribution/$(date +%Y%m%d_%H%M%S)}"

SUITE="${SUITE:-libero_spatial}"
TASK_ID="${TASK_ID:-0}"
NUM_WORLDS="${NUM_WORLDS:-50}"          # must equal the number of paired init states
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-220}"
ACTION_HORIZON="${ACTION_HORIZON:-8}"
INFERENCE_STEPS="${INFERENCE_STEPS:-16}"
RESOLUTION="${RESOLUTION:-256}"
CONTROL_FREQ="${CONTROL_FREQ:-20}"
SEED="${SEED:-0}"
MODEL_SEED="${MODEL_SEED:-0}"
CON="${CON:-1024}"
JAC="${JAC:-1600}"
DEVICE="${DEVICE:-cuda:0}"
OBS_CONVENTION="${OBS_CONVENTION:-fresh}"   # fresh | stale | both
RUNGS="${RUNGS:-L0 L1 L2 L3 L4}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/ladder.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== success attribution ladder ==="
echo "project root : $PROJECT_ROOT"
echo "checkpoint   : $CHECKPOINT"
echo "output       : $OUT_ROOT"
echo "task         : $SUITE/task$TASK_ID   worlds=$NUM_WORLDS  steps=$MAX_EPISODE_STEPS"
echo "seed         : $SEED (model $MODEL_SEED)   budgets con=$CON jac=$JAC"
echo "obs conv     : $OBS_CONVENTION"
echo "rungs        : $RUNGS"
echo

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "FATAL: checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
CKPT_SHA="$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
echo "checkpoint sha256: $CKPT_SHA"
if [[ -n "${EXPECTED_CHECKPOINT_SHA256:-}" && "$CKPT_SHA" != "$EXPECTED_CHECKPOINT_SHA256" ]]; then
  echo "FATAL: checkpoint sha256 mismatch" >&2
  echo "  expected $EXPECTED_CHECKPOINT_SHA256" >&2
  echo "  actual   $CKPT_SHA" >&2
  exit 2
fi

run_rung() {
  local name="$1"; shift
  local out="$OUT_ROOT/${name}.json"
  if [[ -f "$OUT_ROOT/${name}.done" ]]; then
    echo "[$name] already complete, skipping"
    return 0
  fi
  echo "--- [$name] $* ---"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[$name] DRY RUN, not executed"
    return 0
  fi
  # Every rung writes per-episode successes keyed by init_state_index; without that
  # attribution_stats.py cannot pair and will refuse to compare.
  if "$RUNTIME_PYTHON" "$HERE/flow_mjwarp_frozen_eval.py" \
        --checkpoint "$CHECKPOINT" \
        --flow_root "$FLOW_REPO" \
        --suite "$SUITE" --task_id "$TASK_ID" \
        --num_worlds "$NUM_WORLDS" \
        --max_episode_steps "$MAX_EPISODE_STEPS" \
        --action_horizon "$ACTION_HORIZON" \
        --inference_steps "$INFERENCE_STEPS" \
        --settle_steps "${SETTLE_STEPS:-10}" \
        --control_freq "$CONTROL_FREQ" \
        --seed "$SEED" --model_seed "$MODEL_SEED" \
        --con "$CON" --jac "$JAC" --device "$DEVICE" \
        --policy_noise_mode paired_episode \
        --expected_collision_sha256 "${EXPECTED_COLLISION_SHA256:-}" \
        --output "$out" "$@"; then
    touch "$OUT_ROOT/${name}.done"
    echo "[$name] OK -> $out"
  else
    echo "[$name] FAILED (exit $?). Evidence kept at $out" >&2
    echo "$name" >> "$OUT_ROOT/failed_rungs.txt"
    return 1
  fi
}

has_rung() { [[ " $RUNGS " == *" $1 "* ]]; }

# ---------------------------------------------------------------------------
# L0 -- official LIBERO eval loop.  This is the 86% reference.  It does NOT go
# through flow_mjwarp_frozen_eval; it uses the upstream evaluation entry point so
# that "official" means official, not our reimplementation of it.
# ---------------------------------------------------------------------------
if has_rung L0; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "--- [L0] official eval (DRY RUN) ---"
  elif [[ -f "$OUT_ROOT/L0.done" ]]; then
    echo "[L0] already complete, skipping"
  else
    echo "--- [L0] official LIBERO eval loop (reference) ---"
    "$RUNTIME_PYTHON" "$HERE/run_official_libero_eval_paired.py" \
      --checkpoint "$CHECKPOINT" --flow_root "$FLOW_REPO" \
      --suite "$SUITE" --task_id "$TASK_ID" \
      --num_episodes "$NUM_WORLDS" \
      --max_episode_steps "$MAX_EPISODE_STEPS" \
      --action_horizon "$ACTION_HORIZON" \
      --inference_steps "$INFERENCE_STEPS" \
      --settle_steps "${SETTLE_STEPS:-10}" \
      --control_freq "$CONTROL_FREQ" \
      --resolution "$RESOLUTION" \
      --seed "$SEED" --model_seed "$MODEL_SEED" \
      --expected_checkpoint_sha256 "$CKPT_SHA" \
      --output "$OUT_ROOT/L0.json" \
      && touch "$OUT_ROOT/L0.done"
  fi
fi

# L1 -- our runner, CPU physics, CPU render, robosuite OSC_POSE.
has_rung L1 && run_rung L1 \
  --physics_backend cpu --controller robosuite_osc_pose \
  --observation_backend cpu_mujoco --observation_phase stale

# L2 -- swap in our torque OSC. Isolates the controller reimplementation.
has_rung L2 && run_rung L2 \
  --physics_backend cpu --controller warp_torque_osc \
  --observation_backend cpu_mujoco --observation_phase stale

# L3 -- swap in MJWarp physics, keep CPU rendering. Isolates the physics engine.
has_rung L3 && run_rung L3 \
  --physics_backend mjwarp --controller warp_torque_osc \
  --observation_backend cpu_mujoco --observation_phase fresh

# L4 -- full pipeline. This is the 54% number.
has_rung L4 && run_rung L4 \
  --physics_backend mjwarp --controller warp_torque_osc \
  --observation_backend mjwarp --observation_phase fresh \
  --require_gpu_rollout_contract

# Optional stale-convention rungs. audit_observation_parity.py showed the official
# eval feeds STALE observations while our CPU oracle emits FRESH, so without these
# the L2->L3 delta silently mixes "CPU vs MJWarp" with "stale vs fresh".
if [[ "$OBS_CONVENTION" == "stale" || "$OBS_CONVENTION" == "both" ]]; then
  run_rung L3s --physics_backend mjwarp --controller warp_torque_osc \
    --observation_backend cpu_mujoco --observation_phase stale
  run_rung L4s --physics_backend mjwarp --controller warp_torque_osc \
    --observation_backend mjwarp --observation_phase stale \
    --require_gpu_rollout_contract
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo; echo "DRY RUN complete. No rung executed."
  exit 0
fi

# ---------------------------------------------------------------------------
# Paired attribution across whatever rungs actually completed.
# ---------------------------------------------------------------------------
echo; echo "=== paired attribution ==="
LADDER_ARGS=()
for name in L0 L1 L2 L3 L4 L3s L4s; do
  [[ -f "$OUT_ROOT/${name}.json" ]] && LADDER_ARGS+=("${name}=$OUT_ROOT/${name}.json")
done

if (( ${#LADDER_ARGS[@]} < 2 )); then
  echo "fewer than two rungs completed; nothing to attribute." >&2
  echo "completed: ${LADDER_ARGS[*]:-none}" >&2
  exit 1
fi

"$RUNTIME_PYTHON" "$HERE/attribution_stats.py" \
  --ladder "${LADDER_ARGS[@]}" \
  --output "$OUT_ROOT/attribution.json"

echo
echo "ladder complete: $OUT_ROOT"
echo "  per-rung results : $OUT_ROOT/L*.json"
echo "  attribution      : $OUT_ROOT/attribution.json"
echo "  log              : $LOG"
[[ -f "$OUT_ROOT/failed_rungs.txt" ]] && \
  echo "  FAILED RUNGS     : $(tr '\n' ' ' < "$OUT_ROOT/failed_rungs.txt")"
exit 0
