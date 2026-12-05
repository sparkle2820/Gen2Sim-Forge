#!/usr/bin/env bash
# Domain post-training: TurboVLA on MJWarp-rendered LIBERO, warm-started from the
# released checkpoint.  Direction per the pipeline rule -- train in the MJWarp
# visual domain, judge with CPU MuJoCo.
#
# LR: 5e-6, a tenth of the released 5e-5 peak.  The released recipe trains FROM
# SCRATCH over 80k steps of cosine, so by the end its effective LR is near zero;
# warm-starting at the from-scratch peak is precisely what destroyed the Flow line
# (165 -> 1..3, recoverable only by reverting the action head).  Conservative
# first, then measure.
#
# Steps: 273,062 frames / global batch 128 ~= 2133 steps ~= 1 epoch.  "1 epoch is
# the peak" is the other thing the Flow line established empirically.
set -uo pipefail
T=$TURBOVLA
A=$TURBOVLA_ASSETS/weights
OUT=<artifacts-root>/turbovla_mjwarp_ft_20260809
PY=$CONDA_ROOT/envs/flowmatch-qwen/bin/python

mkdir -p "$OUT/ckpt"
# resume_mode=model discovers "<prefix>_*.pth" in checkpoint_dir; seed it with the
# released weights so training continues from them instead of from scratch.
cp -n "$A/TurboVLA/checkpoints/libero/spatial.pth" "$OUT/ckpt/turbovla_step_0.pth"

cat > "$OUT/CONDITIONS.txt" <<EOF
direction   train in MJWarp visual domain, judge with CPU MuJoCo (pipeline rule)
init        $A/TurboVLA/checkpoints/libero/spatial.pth  (resume_mode=model)
data        RLDS from MJWarp-rendered corpus: 1690 episodes / 273,062 steps,
            verified frame-for-frame against the parquet source
stats       official libero_all4_no_noops -- NOT recomputed, because the released
            action head was trained under that normalisation and changing it
            would break the warm start
lr          5e-6 (1/10 of the released from-scratch peak 5e-5)
steps       2200 (~1 epoch at global batch 128)
gpus        2 x 3090, batch 16 x grad_accum 4 x 2 = global 128
started     $(date -u +%FT%TZ)
EOF

cd "$T"
$CONDA_ROOT/envs/tvla-train/bin/torchrun --nproc_per_node=2 --master_port=29517 experiments/libero/train.py \
  --dataset_dirs $TFDS_DATA_DIR/mj_warp_libero/1.0.0 \
  --stats_path experiments/libero/configs/libero_all4_stats.json \
  --stats_key libero_all4_no_noops \
  --dinov3_path "$A/dinov3-vitb16-pretrain-lvd1689m" \
  --bert_path "$A/bert-base-uncased" \
  --checkpoint_dir "$OUT/ckpt" --checkpoint_prefix turbovla_step \
  --pretrained_init_ckpt $TURBOVLA_ASSETS/weights/TurboVLA/checkpoints/libero/spatial.pth \
  --no_require_feature_enhancer_preload --no_require_text_proj_preload --no_load_text_projection_from_init \
  --resume_mode model \
  --batch_size 16 --grad_accum_steps 4 \
  --lr 5e-6 --head_lr 5e-6 --dinov3_lr 5e-6 --warmup_steps 100 --max_steps 2200 \
  --seed 42 \
  > "$OUT/train.log" 2>&1
echo "rc=$? $(date -u +%FT%TZ)" >> "$OUT/train.log"
