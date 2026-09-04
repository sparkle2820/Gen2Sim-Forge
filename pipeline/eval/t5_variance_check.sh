#!/usr/bin/env bash
# Is libero_spatial task5's 20% a stable number, or noise?
#
# docs/08 2.1 established the 20% is an ENVIRONMENT defect: settling slides the
# bowl 37.1 mm off the ramekin (radius 23 mm), so "the black bowl on the ramekin"
# stops picking out one of the two black bowls.  A task that has degenerated into
# a coin flip can swing widely between runs -- and the domain-post-trained
# checkpoint just scored 54% on it, which would flip the whole suite comparison
# from -2.4pp to +3.7pp if taken at face value.
#
# Cheapest discriminator: run the RELEASED weights on t5 across several seeds.
# If 20% is itself unstable, the 54% is not evidence of anything.
set -uo pipefail
T=$TURBOVLA
A=$TURBOVLA_ASSETS/weights
OUT=$TMP/t5_variance; mkdir -p "$OUT"
cd "$T"
for S in 7 11 23 42; do
  d="$OUT/seed$S"; [[ -f "$d/done" ]] && continue
  mkdir -p "$d"
  MUJOCO_GL=osmesa HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=$T:$PROJECT_ROOT/LIBERO \
  $CONDA_ROOT/envs/flowmatch-qwen/bin/python experiments/libero/evaluate.py \
    --ckpt_path "$A/TurboVLA/checkpoints/libero/spatial.pth" \
    --dinov3_path "$A/dinov3-vitb16-pretrain-lvd1689m" \
    --bert_path "$A/bert-base-uncased" \
    --stats_path experiments/libero/configs/libero_all4_stats.json \
    --stats_key libero_all4_no_noops \
    --task_suite_name libero_spatial --task_ids 5 \
    --num_trials_per_task 50 --chunk_size 12 --num_open_loop_steps 12 --seed "$S" \
    > "$d/run.log" 2>&1
  n=$(grep -oE 'running=[0-9]+/[0-9]+' "$d/run.log" | tail -1)
  echo "seed $S -> $n" >> "$OUT/summary.txt"
  touch "$d/done"
done
echo "T5VAR_DONE" >> "$OUT/summary.txt"
