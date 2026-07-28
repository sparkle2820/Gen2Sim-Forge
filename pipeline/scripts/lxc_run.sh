#!/usr/bin/env bash
#
# lxc_run.sh — self-contained OpenVLA-OFT train + eval on LIBERO for the LXC box.
#
# Why this exists: the campus-net VPN and the LXC can't be reached at the same
# time, so this bundles everything from LIBERO_OpenVLA-OFT_复现报告.md into ONE
# command you can launch unattended on the LXC (no live debugging needed).
#
# Usage (on the LXC):
#   bash scripts/lxc_run.sh all      # train, then eval   (default)
#   bash scripts/lxc_run.sh train    # train only
#   bash scripts/lxc_run.sh eval     # eval only (auto-detects newest checkpoint)
#
#   # run detached, survives disconnect, logs to file:
#   nohup bash scripts/lxc_run.sh all >/dev/null 2>&1 &   # (script also tees its own log)
#
# Override any default via env var, e.g.:
#   DATASET=libero_object_no_noops SUITE=libero_object MAX_STEPS=50000 bash scripts/lxc_run.sh all
#
set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Config (defaults per 复现报告 2026-07-02; override via environment variables)
# ─────────────────────────────────────────────────────────────────────────────
REPO=${REPO:-${PROJECT_ROOT:-$HOME/openvla-oft}}
CONDA_SH=${CONDA_SH:-${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}}
ENV_NAME=${ENV_NAME:-openvla-oft}

VLA_PATH=${VLA_PATH:-$REPO/weights/openvla-7b}
DATA_ROOT=${DATA_ROOT:-$REPO/datasets/rlds}
DATASET=${DATASET:-libero_spatial_no_noops}   # RLDS dataset name (must exist under DATA_ROOT)
SUITE=${SUITE:-libero_spatial}                # eval task suite (pair with DATASET!)
RUN_ROOT=${RUN_ROOT:-$REPO/runs}

# Training hyperparameters (报告 §5.1)
NPROC=${NPROC:-1}                 # GPUs. Report used single-card. For DDP set NPROC=2.
BATCH=${BATCH:-1}                 # per-GPU batch size
GRAD_ACCUM=${GRAD_ACCUM:-8}       # effective batch = NPROC * BATCH * GRAD_ACCUM
MAX_STEPS=${MAX_STEPS:-200000}
SAVE_FREQ=${SAVE_FREQ:-10000}
LR=${LR:-5e-4}
LORA_RANK=${LORA_RANK:-32}

# ⚠️ These MUST be identical between training and eval, or eval silently mismatches
# the trained model. They are shared variables here on purpose so they can't drift.
#   报告 trained with finetune.py DEFAULTS → 1 image, no proprio (values below).
#   Canonical LIBERO.md recipe uses NUM_IMAGES=2, USE_PROPRIO=True. To follow the
#   paper recipe instead, run with:  NUM_IMAGES=2 USE_PROPRIO=True bash scripts/lxc_run.sh all
NUM_IMAGES=${NUM_IMAGES:-1}       # 1 = third-person only; 2 = + wrist cam
USE_PROPRIO=${USE_PROPRIO:-False}
USE_FILM=${USE_FILM:-False}
IMAGE_AUG=${IMAGE_AUG:-True}      # eval center_crop is tied to this below

# Eval checkpoint dir. Empty → auto-detect newest "*<DATASET>*_chkpt" under RUN_ROOT
# (the run_id naming in finetune.py changes across versions, so we don't hardcode it).
CHECKPOINT=${CHECKPOINT:-}

MODE=${1:-all}                    # train | eval | all

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ENV_NAME"

# LXC has no GPU P2P/IB; single-process is unaffected but keep these for DDP (报告 §8).
export WANDB_MODE=disabled
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

cd "$REPO"

TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$RUN_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/lxc_${MODE}_${TS}.log"

# Tee everything (stdout+stderr) to the log file for after-the-fact inspection.
exec > >(tee -a "$LOG_FILE") 2>&1

echo "════════════════════════════════════════════════════════════════"
echo "  lxc_run.sh  mode=$MODE  ts=$TS"
echo "  repo=$REPO  env=$ENV_NAME"
echo "  dataset=$DATASET  suite=$SUITE"
echo "  nproc=$NPROC batch=$BATCH grad_accum=$GRAD_ACCUM max_steps=$MAX_STEPS"
echo "  lora_rank=$LORA_RANK  num_images=$NUM_IMAGES  use_proprio=$USE_PROPRIO"
echo "  image_aug=$IMAGE_AUG  use_film=$USE_FILM"
echo "  log → $LOG_FILE"
echo "════════════════════════════════════════════════════════════════"

# ─────────────────────────────────────────────────────────────────────────────
# Preflight — fail fast with a clear message (you won't be watching this live)
# ─────────────────────────────────────────────────────────────────────────────
preflight() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || echo "[warn] nvidia-smi not found"
  [ -e "$VLA_PATH" ]                || { echo "[FATAL] VLA_PATH not found: $VLA_PATH"; exit 1; }
  [ -d "$DATA_ROOT/$DATASET" ]      || { echo "[FATAL] RLDS dataset not found: $DATA_ROOT/$DATASET"; exit 1; }
  python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" \
                                    || { echo "[FATAL] torch.cuda not available in env '$ENV_NAME'"; exit 1; }
}

# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────
run_train() {
  echo; echo "── TRAIN ─────────────────────────────────────────────────────"
  torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    vla-scripts/finetune.py \
    --vla_path "$VLA_PATH" \
    --data_root_dir "$DATA_ROOT" \
    --dataset_name "$DATASET" \
    --run_root_dir "$RUN_ROOT" \
    --batch_size "$BATCH" \
    --grad_accumulation_steps "$GRAD_ACCUM" \
    --max_steps "$MAX_STEPS" \
    --save_freq "$SAVE_FREQ" \
    --learning_rate "$LR" \
    --lora_rank "$LORA_RANK" \
    --use_l1_regression True \
    --use_diffusion False \
    --num_images_in_input "$NUM_IMAGES" \
    --use_proprio "$USE_PROPRIO" \
    --use_film "$USE_FILM" \
    --image_aug "$IMAGE_AUG"
  echo "── TRAIN done ────────────────────────────────────────────────"
}

# ─────────────────────────────────────────────────────────────────────────────
# Eval  (correct flags — 报告 §7.4's --vla_path/--checkpoint_dir/--suite/--task_id
#        are all wrong; the real script uses the ones below and has no --task_id.)
# ─────────────────────────────────────────────────────────────────────────────
run_eval() {
  echo; echo "── EVAL ──────────────────────────────────────────────────────"
  local ckpt="$CHECKPOINT"
  if [ -z "$ckpt" ]; then
    ckpt=$(ls -dt "$RUN_ROOT"/*"$DATASET"*_chkpt 2>/dev/null | head -n1 || true)
    [ -n "$ckpt" ] || { echo "[FATAL] No checkpoint '*${DATASET}*_chkpt' under $RUN_ROOT. Set CHECKPOINT=..."; exit 1; }
    echo "[eval] auto-detected newest checkpoint: $ckpt"
  fi
  [ -d "$ckpt" ] || { echo "[FATAL] checkpoint dir not found: $ckpt"; exit 1; }

  # center_crop should be True iff trained with random-crop image aug.
  local center_crop="$IMAGE_AUG"

  python experiments/robot/libero/run_libero_eval.py \
    --pretrained_checkpoint "$ckpt" \
    --task_suite_name "$SUITE" \
    --lora_rank "$LORA_RANK" \
    --num_images_in_input "$NUM_IMAGES" \
    --use_proprio "$USE_PROPRIO" \
    --use_film "$USE_FILM" \
    --use_l1_regression True \
    --use_diffusion False \
    --center_crop "$center_crop" \
    --unnorm_key "$DATASET"
  echo "── EVAL done ─────────────────────────────────────────────────"
}

# ─────────────────────────────────────────────────────────────────────────────
main() {
  preflight
  case "$MODE" in
    train) run_train ;;
    eval)  run_eval ;;
    all)   run_train; run_eval ;;
    *)     echo "Unknown mode '$MODE' (use: train | eval | all)"; exit 2 ;;
  esac
  echo; echo "✅ lxc_run.sh finished (mode=$MODE). Log: $LOG_FILE"
}
main
