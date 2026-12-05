#!/usr/bin/env bash
# Sweep the co-adaptation duration: for each N, fine-tune N epochs in-domain,
# revert the UNet, and evaluate L4@384. Produces the curve in docs/05 §3.
#
# The curve is single-peaked at 1 epoch:
#   0.06ep 168 | 0.12ep 197 | 0.25ep 170 | 0.5ep 252 | 1ep 300.6 | 2ep 271 |
#   3ep 167 | 6ep 83 | 11ep 5
# Below 0.25 epoch there is no gain; past 2 epochs the effect collapses.
#
# Usage:
#   EPOCHS="1 2 3" REPS=2 bash run_coadapt_revert_sweep.sh
#   EPOCHS="1" REPS=10 bash run_coadapt_revert_sweep.sh      # the headline config
#
# Two failure modes this script exists to avoid
#
#   1. Reporting "no checkpoint produced" when the checkpoint is right there.
#      `--cp_name X` produces `cp-X-latest.pth`, NOT `cp-<prefix>_X-latest.pth`.
#      A driver that guessed the prefix wrong announced four training failures
#      that had in fact all succeeded, and burned 19 GPU-minutes. So when the
#      expected file is absent this script prints the exact path it looked for
#      AND lists what is actually on disk -- a "file missing" claim without both
#      is not worth making.
#
#   2. Two batches sharing one GPU domain. A second batch's cleanup() once
#      SIGTERM'd the first batch's node, after which the recorder happily
#      captured the *other* batch's output: two runs, byte-identical results.
#      Hence the lock, and the refusal to "clean up and proceed".
set -uo pipefail

FLOW_REPO="${FLOW_REPO:-/root/flow_matching}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/openvla-oft}"
PY="${RUNTIME_PYTHON:-/root/miniconda3/envs/flowmatch-qwen/bin/python}"
K="${CKPT_DIR:-$FLOW_REPO/checkpoints/libero/unet_qwen}"
DONOR="${DONOR:-$K/cp-qwen_lora-1400.pth}"
WORK="${WORK:-/root/mujoco_warp_artifacts/coadapt_sweep}"
SURGERY="${SURGERY:-$(dirname "$0")/revert_unet_surgery.py}"
EVAL_SH="${EVAL_SH:-$(dirname "$0")/rerun_l4_eval.sh}"
EPOCHS="${EPOCHS:-1}"
REPS="${REPS:-2}"
DEV="${DEV:-cuda:1}"
LR="${LR:-1e-4}"

mkdir -p "$WORK"
LOG="$WORK/sweep.log"
log() { echo "[$(date -u +%F' '%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { echo "[$(date -u +%F' '%H:%M:%S)] FATAL: $*" | tee -a "$LOG" >&2; exit 1; }

exec 9>"$WORK/.lock"
flock -n 9 || die "another sweep holds $WORK/.lock -- refusing to share a GPU domain"

[[ -f "$DONOR" ]]   || die "donor checkpoint missing: $DONOR"
[[ -f "$SURGERY" ]] || die "surgery script missing: $SURGERY"
[[ -f "$EVAL_SH" ]] || die "eval driver missing: $EVAL_SH"

for E in $EPOCHS; do
  CPN="coadapt${E}ep"
  CK="$K/cp-${CPN}-latest.pth"        # `--cp_name X` -> `cp-X-latest.pth`
  SUR="$WORK/revert_${CPN}.pth"
  OUT="$WORK/l4_${CPN}"

  if [[ -f "$OUT/rep1/L4.json" ]]; then log "${E}ep already evaluated, skipping"; continue; fi

  if [[ ! -f "$SUR" ]]; then
    if [[ ! -f "$CK" ]]; then
      log "--- training $E epoch(s) at lr=$LR ---"
      cd "$FLOW_REPO"
      LIBERO_HF_LOCAL="${LIBERO_HF_LOCAL:-$PROJECT_ROOT/runs_flow_mjwarp/mjwarp_domain_dataset_official}" \
      MUJOCO_GL=osmesa LIBERO_ROOT="$PROJECT_ROOT/LIBERO" PYTHONPATH="$PROJECT_ROOT/LIBERO" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="${DEV##*:}" \
      "$PY" -u examples/flow_libero_unet_qwen.py \
        --save_cp --cp_name "$CPN" \
        --init_weights_cp "$DONOR" \
        --lr "$LR" --warmup_steps 500 \
        --batchsize 128 --num_epochs 30 --scheduler_num_epochs 30 \
        --num_workers 6 --prefetch_factor 4 --text_max_len 32 \
        --save_latest_interval 1 --stop_after_epoch $(( E - 1 )) --seed 0 \
        > "$WORK/train_${CPN}.log" 2>&1
    fi
    if [[ ! -f "$CK" ]]; then
      log "${E}ep: expected checkpoint does not exist: $CK"
      log "${E}ep: what IS on disk matching this name:"
      ls -1 "$K"/cp-*"${CPN}"*.pth 2>&1 | sed 's/^/      /' | tee -a "$LOG"
      log "${E}ep: (see train_${CPN}.log) -- skipping"
      continue
    fi
    log "--- revert surgery for ${E}ep ---"
    "$PY" "$SURGERY" --coadapted "$CK" --donor "$DONOR" --out "$SUR" \
      >> "$LOG" 2>&1 || { log "${E}ep: surgery refused -- skipping"; continue; }
  fi

  log "--- evaluating ${E}ep (k=$REPS) ---"
  CKPT="$SUR" OUT="$OUT" REPS="$REPS" DEV="$DEV" \
    PROJECT_ROOT="$PROJECT_ROOT" FLOW_REPO="$FLOW_REPO" RUNTIME_PYTHON="$PY" \
    bash "$EVAL_SH" >> "$LOG" 2>&1

  V=$("$PY" - "$OUT" <<'PYV'
import glob, json, re, sys
fs = sorted(glob.glob(f"{sys.argv[1]}/rep*/L4.json"),
            key=lambda f: int(re.search(r"rep(\d+)", f).group(1)))
print(",".join(str(json.load(open(f))["official_successes"]) for f in fs) or "NONE")
PYV
)
  log "${E}ep -> $V / 384"
done

log "=== sweep done ==="
log "reference curve (docs/05 §3): 0.5ep 252 | 1ep 300.6 (k=10) | 2ep 271 | 3ep 167 | 6ep 83"
log "NOTE: k<8 points locate the peak only; they are not quotable scores."
