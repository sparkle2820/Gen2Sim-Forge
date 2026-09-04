#!/usr/bin/env bash
# RLinf trainer, MJWarp env backend. Previously an ad-hoc command line, which
# is how the seed-floor run lost its `cp -n` step: an invocation that lives only
# in shell history cannot be diffed against the next one.
set -euo pipefail
LOG="${1:-/root/rlinf_run/mjwarp_run$(date +%H%M%S).log}"
export RLINF_RUN_DIR=/root/rlinf_run
export EMBODIED_PATH=/root/vendor/RLinf/examples/embodiment
export PYTHONPATH=/root/rlinf_run:/root/openvla-oft/scripts:/root/TurboVLA:/root/openvla-oft/LIBERO:/root/vendor/RLinf
export LIBERO_ROOT=/root/openvla-oft/LIBERO
export MUJOCO_GL=osmesa
export CUDA_VISIBLE_DEVICES=1
export RLINF_REGISTER_TURBOVLA=1
cd /root/rlinf_run
nice -n 10 /root/miniconda3/envs/rlinf-train/bin/python train_turbovla.py > "$LOG" 2>&1
rc=$?
# The registration is silent when it fails in a Ray worker, and the run then
# falls back to RLinf's CPU LIBERO without saying so.
grep -q "sitecustomize.*注册失败" "$LOG" && { echo "REGISTRATION FAILED"; exit 5; }
grep -qE "OffScreenRenderEnv|SubprocVectorEnv" "$LOG" && { echo "FELL BACK TO CPU LIBERO"; exit 6; }
grep -q "mujoco_warp" "$LOG" || { echo "MJWarp never loaded"; exit 7; }
echo "rc=$rc  log=$LOG"
