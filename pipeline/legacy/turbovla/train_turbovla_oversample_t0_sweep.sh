#!/usr/bin/env bash
# t0-oversampled SFT sweep: same recipe that produced turbovla_step_2200.pth
# (CONDITIONS.txt at /root/mujoco_warp_artifacts/turbovla_mjwarp_ft_20260809/,
# reproduced from train.log's own args dump), with two changes:
#
#   1. pipeline/scripts/turbovla_task_oversample.py installed -- libero_10/t0
#      episodes get weight 49/33 (FIX_REPORT.md §8.2: t0 had 33 episodes in
#      this corpus against 49 for its exact scene-sharing sibling t1).
#      Every other task's weight is implicitly 1.0 -- stock behaviour,
#      bit-for-bit (test_weight_one_always_yields_exactly_one_repeat_and_
#      never_touches_rng pins this).
#   2. --max_steps raised from 2200 (~1 nominal corpus pass) to 6000
#      (~2.8 nominal passes) as a CHECKPOINT SWEEP CEILING, not a claim that
#      6000 is "the right" step count. See README_oversample_t0_sweep.md for
#      why: the original 2200/~1-epoch choice was borrowed from a DIFFERENT
#      architecture's empirical peak (docs/12 §2: "「1 epoch 是峰值」由 Flow
#      线实测" -- the flow-matching/UNet policy line, not TurboVLA itself),
#      and docs/12 §6bis already measured THIS EXACT recipe regressing
#      libero_10 by -6.0pp (concentrated in t9/t3/t8/t2, not t0/t1) relative
#      to the pre-finetune spatial.pth baseline. Committing to a bigger fixed
#      epoch count by feel would repeat that mistake in the other direction.
#      --save_steps stays at the original's 1000, so this produces
#      checkpoints at 1000/2000/3000/4000/5000/6000 -- every one of them
#      must be evaluated (run_oversample_t0_sweep_eval.sh does this) before
#      any of them gets called "the" fix.
#
# Everything else below is copied verbatim from train.log's own printed args
# (precision=fp32, dinov3_precision=bf16_autocast, freeze_text_encoder is
# the trainer's own default -- see trainer.py:118 `set_defaults(freeze_text_
# encoder=True)`, not something this script turns on).
# Not `-e`: a failed torchrun must still fall through to record TRAIN_DONE
# with the real rc, the way run_suite_eval.sh does -- `set -e` would exit
# the script at the failing line, before rc is ever written down, and a
# crashed run with no DONE marker is indistinguishable from one still running.
set -uo pipefail

RUN_TAG="${RUN_TAG:-oversample_t0_sweep_20260829}"
CKPT_DIR="/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_${RUN_TAG}/ckpt"
LOG_DIR="/root/mujoco_warp_artifacts/turbovla_mjwarp_ft_${RUN_TAG}"
INIT_CKPT=/root/turbovla_assets/weights/TurboVLA/checkpoints/libero/spatial.pth
mkdir -p "$CKPT_DIR"

# ★ Seed the SFT starting point as step_0 inside CKPT_DIR before launching.
#
# `--pretrained_init_ckpt` does NOT load the trunk weights. trainer.py resumes
# from `get_latest_checkpoint(args.checkpoint_dir, args.checkpoint_prefix)` --
# i.e. it only ever looks INSIDE checkpoint_dir -- and uses
# `pretrained_init_ckpt` solely for the feature-enhancer / text-projection
# preloads, all three of which this recipe deliberately disables (docs/12 §2:
# "三个 preload 开关全关"). With an empty checkpoint_dir the run therefore logs
#     no checkpoint resumed, train from current initialization
# and trains FROM SCRATCH, silently: no error, no warning, plausible-looking
# loss curve. That is exactly what the first sweep did (2026-08-30) -- it
# started at loss 0.361 where the real fine-tune starts at 0.0725, and its six
# checkpoints scored 0/0/0/10/0/40 % on t0 against the 70 % baseline. 2.6 h of
# GPU wasted testing a hypothesis it was not actually testing.
#
# The original 20260809 run got this right by placing a byte-identical copy of
# spatial.pth at ckpt/turbovla_step_0.pth (verified: same sha256), which is what
# its log line `resume from .../turbovla_step_0.pth with mode=model` reports.
# Reproduce that here rather than leaving it as unwritten operator knowledge.
if [ ! -f "$CKPT_DIR/turbovla_step_0.pth" ]; then
  cp "$INIT_CKPT" "$CKPT_DIR/turbovla_step_0.pth" || exit 2
fi
# Fail closed: a from-scratch run must never again masquerade as a fine-tune.
if [ ! -s "$CKPT_DIR/turbovla_step_0.pth" ]; then
  echo "E_NO_INIT: $CKPT_DIR/turbovla_step_0.pth missing; refusing to train from scratch" >&2
  exit 2
fi

cat > "$LOG_DIR/CONDITIONS.txt" <<EOF
direction   train in MJWarp visual domain, judge with CPU MuJoCo (pipeline rule)
init        /root/turbovla_assets/weights/TurboVLA/checkpoints/libero/spatial.pth  (resume_mode=model)
data        RLDS from MJWarp-rendered corpus: 1690 episodes / 273,062 steps (same
            corpus as turbovla_mjwarp_ft_20260809), t0 oversampled 49/33 --
            pipeline/scripts/turbovla_task_oversample.py, weight derivation in
            osc_matrix_damping_fix_20260828/FIX_REPORT.md §8.2/§9
stats       official libero_all4_no_noops -- NOT recomputed (same as baseline)
lr          5e-6 (unchanged from baseline)
steps       max_steps=6000 (~2.8 nominal corpus passes), save_steps=1000 --
            SWEEP CEILING, not a chosen final step count. See
            README_oversample_t0_sweep.md for the checkpoint-and-validate
            methodology; every checkpoint below must clear it before use.
gpus        2 x 3090, batch 16 x grad_accum 4 x 2 = global 128 (unchanged)
started     $(date -Is)
baseline    /root/mujoco_warp_artifacts/turbovla_mjwarp_ft_20260809/CONDITIONS.txt
EOF

cd /root/TurboVLA

# Absolute path, not bare `torchrun`: a non-interactive `ssh host 'cmd'` shell
# does not source the conda init that puts an env's bin/ on PATH, so a bare
# `torchrun` dies with "No such file or directory" the moment this is launched
# over SSH (measured 2026-08-30 on the first smoke run). tvla-train is the env
# the ORIGINAL turbovla_step_2200.pth training used -- it is the one with
# `turbovla` + `tensorflow_datasets` importable; rlinf-train also has a
# torchrun binary but is the rollout/eval env, so picking it by PATH accident
# would silently train under a different dependency set.
TORCHRUN="${TORCHRUN:-/root/miniconda3/envs/tvla-train/bin/torchrun}"
PYTHONPATH="/root/openvla-oft/scripts:/root/TurboVLA${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

"$TORCHRUN" --nproc_per_node=2 /root/rlinf_run/train_turbovla_oversample_t0_sweep.py \
  --dinov3_path /root/turbovla_assets/weights/dinov3-vitb16-pretrain-lvd1689m \
  --bert_path /root/turbovla_assets/weights/bert-base-uncased \
  --pretrained_init_ckpt /root/turbovla_assets/weights/TurboVLA/checkpoints/libero/spatial.pth \
  --resume_mode model \
  --checkpoint_dir "$CKPT_DIR" \
  --checkpoint_prefix turbovla_step \
  --dataset_dirs /root/tensorflow_datasets/mj_warp_libero/1.0.0 \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --dinov3_precision bf16_autocast \
  --precision fp32 \
  --batch_size 16 \
  --grad_accum_steps 4 \
  --lr 5e-6 \
  --head_lr 5e-6 \
  --dinov3_lr 5e-6 \
  --weight_decay 1e-10 \
  --head_weight_decay 1e-10 \
  --dinov3_weight_decay 1e-10 \
  --warmup_steps 100 \
  --min_lr_ratio 1.0 \
  --max_steps 6000 \
  --save_steps 1000 \
  --text_padding_length 21 \
  --text_layout_path experiments/libero/configs/online_text_layout.json \
  --no_require_feature_enhancer_preload \
  --no_require_text_proj_preload \
  --no_load_text_projection_from_init \
  2>&1 | tee "$LOG_DIR/train.log"
rc=${PIPESTATUS[0]}

# Assert the run actually resumed. Belt-and-braces with the pre-launch check
# above: that one proves the FILE was in place, this one proves the trainer
# READ it. `CLAUDE.md`'s own rule -- "assert that the effective value equals
# the requested one" -- the pre-launch check alone would still pass if some
# future trainer change stopped looking in checkpoint_dir.
if grep -qa "no checkpoint resumed" "$LOG_DIR/train.log"; then
  printf 'TRAIN_INVALID rc=%s reason=trained_from_scratch end=%s\n' \
    "$rc" "$(date -Is)" | tee "$LOG_DIR/train.DONE"
  echo "E_FROM_SCRATCH: trainer logged 'no checkpoint resumed' -- these" >&2
  echo "  checkpoints are NOT a fine-tune of $INIT_CKPT and must not be" >&2
  echo "  compared against the turbovla_step_2200.pth baseline." >&2
  exit 3
fi

printf 'TRAIN_DONE rc=%s end=%s\n' "$rc" "$(date -Is)" | tee "$LOG_DIR/train.DONE"
exit "$rc"
