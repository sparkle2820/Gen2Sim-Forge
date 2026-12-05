#!/usr/bin/env bash
# In-domain post-training: fine-tune the flow policy on MJWarp-rendered observations.
#
# Why in-domain instead of another domain adapter
# -----------------------------------------------
# MJWarp's batch renderer is documented upstream as "a single hit raycaster optimized
# for high throughput and low fidelity" (lambertian diffuse only, no physically based
# material properties), while MuJoCo's offscreen renderer rasterizes with 4x MSAA.
# The images differ *by design*, so trying to align them fights the tool.  MJWarp
# exists to give training high-throughput parallel rollouts, so the policy should live
# in MJWarp's visual domain.
#
# This stage needs no RL and no reward engineering: it is plain imitation learning on
# the same expert actions, with only the images swapped.  The prerequisites are
# already established -- MJWarp physics scores 92-94% under CPU images, and expert
# replay passes the official semantic gate at 40/40 -- so the visual domain is the
# only variable.
#
# Sequencing: no domain randomization in this stage
# -------------------------------------------------
# Domain randomization is not an alternative to in-domain training, it is an
# augmentation *inside* it, and the two compose.  They are staged only for
# attributability: if DR is switched on from the start and the policy underperforms,
# there is no way to tell whether the cause is the domain, the randomization, or the
# training setup.  Stage 2 (`DOMAIN_RANDOMIZE=1`, not implemented here yet) needs this
# baseline to be measured against.
#
# What changes about the acceptance criteria
# ------------------------------------------
# After in-domain post-training the CPU official evaluation stops being the reference
# and becomes a *transfer test*.  The primary success gate becomes the MJWarp
# closed-loop rate; CPU strict answers "does a MJWarp-domain policy still transfer
# back to CPU".  That flip has to be recorded in ACCEPTANCE_SPEC.md, or the numbers
# will be compared against the wrong baseline.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$HERE/.." && pwd)}"
FLOW_REPO="${FLOW_REPO:-$HOME/flow_matching}"
RUNTIME_PYTHON="${RUNTIME_PYTHON:-python3}"

# Warm start. cp1400 is the default because its CPU-strict sweep tells us whether it
# is a better starting point than cp800 before we spend GPU on fine-tuning.
RESUME_CP="${RESUME_CP:-$FLOW_REPO/checkpoints/libero/unet_qwen/cp-qwen_lora-1400.pth}"
DATASET_ROOT="${DATASET_ROOT:-$PROJECT_ROOT/runs_flow_mjwarp/mjwarp_domain_dataset}"
REFERENCE_SNAPSHOT="${REFERENCE_SNAPSHOT:-}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
TASK_IDS="${TASK_IDS:-all}"
DEMO_IDS="${DEMO_IDS:-all}"
RESOLUTION="${RESOLUTION:-256}"
FRAME_STRIDE="${FRAME_STRIDE:-1}"
DEVICE="${DEVICE:-cuda:0}"

CP_NAME="${CP_NAME:-qwen_lora_mjwarp_domain}"
EPOCHS="${EPOCHS:-60}"
BATCHSIZE="${BATCHSIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-12}"
TEXT_MAX_LEN="${TEXT_MAX_LEN:-32}"
SEED="${SEED:-0}"
STAGE="${STAGE:-all}"          # dataset | train | all
DRY_RUN="${DRY_RUN:-0}"

echo "=== MJWarp in-domain post-training ==="
echo "resume       : $RESUME_CP"
echo "dataset root : $DATASET_ROOT"
echo "suites       : $SUITES"
echo "stage        : $STAGE"
echo

# Preflight: fail loudly here rather than after the dataset build. The default
# python3 is the system interpreter and has neither pyarrow nor torch.
for MOD in pyarrow h5py numpy PIL; do
  if ! "$RUNTIME_PYTHON" -c "import $MOD" 2>/dev/null; then
    echo "FATAL: \$RUNTIME_PYTHON ($RUNTIME_PYTHON) cannot import $MOD." >&2
    echo "       Set RUNTIME_PYTHON to the conda interpreter, e.g." >&2
    echo "       RUNTIME_PYTHON=\$HOME/miniconda3/envs/flowmatch-qwen/bin/python" >&2
    exit 2
  fi
done

if [[ ! -f "$RESUME_CP" ]]; then
  echo "FATAL: warm-start checkpoint not found: $RESUME_CP" >&2
  exit 2
fi
if [[ -z "$REFERENCE_SNAPSHOT" ]]; then
  # Guessing task_index would silently mistrain the language conditioning.
  GUESS=$(ls -d /root/.cache/huggingface/hub/datasets--physical-intelligence--libero/snapshots/*/ 2>/dev/null | head -1 || true)
  if [[ -n "$GUESS" ]]; then
    REFERENCE_SNAPSHOT="${GUESS%/}"
    echo "reference snapshot auto-detected: $REFERENCE_SNAPSHOT"
  else
    echo "FATAL: set REFERENCE_SNAPSHOT to the original HF snapshot dir." >&2
    echo "       It supplies the authoritative task_index<->language mapping;" >&2
    echo "       inventing indices would mistrain the language conditioning." >&2
    exit 2
  fi
fi

# --------------------------------------------------------------------------- #
# Stage 1: re-render the demonstrations through MJWarp
# --------------------------------------------------------------------------- #
if [[ "$STAGE" == "dataset" || "$STAGE" == "all" ]]; then
  for SUITE in $SUITES; do
    MARK="$DATASET_ROOT/.done_$SUITE"
    if [[ -f "$MARK" ]]; then echo "[skip] dataset $SUITE"; continue; fi
    echo "--- building MJWarp dataset: $SUITE ---"
    if [[ "$DRY_RUN" == "1" ]]; then echo "  DRY RUN"; continue; fi
    MUJOCO_GL=osmesa PYTHONPATH="$PROJECT_ROOT/LIBERO:${PYTHONPATH:-}" \
    "$RUNTIME_PYTHON" "$HERE/build_mjwarp_demo_dataset.py" \
      --suite "$SUITE" --task_ids "$TASK_IDS" --demo_ids "$DEMO_IDS" \
      --output_root "$DATASET_ROOT" \
      --reference_snapshot "$REFERENCE_SNAPSHOT" \
      --resolution "$RESOLUTION" --frame_stride "$FRAME_STRIDE" \
      --device "$DEVICE" --verify_orientation \
      && touch "$MARK"
  done
  echo
  echo "dataset rows per suite:"
  "$RUNTIME_PYTHON" - "$DATASET_ROOT" <<'PY'
import glob, sys
import pyarrow.parquet as pq
root = sys.argv[1]
total = 0
for f in sorted(glob.glob(f"{root}/data/**/*.parquet", recursive=True)):
    n = pq.ParquetFile(f).metadata.num_rows
    total += n
    print(f"  {f.split('/data/')[-1]:40s} {n:>7d}")
print(f"  {'TOTAL':40s} {total:>7d}")
PY
fi

# --------------------------------------------------------------------------- #
# Stage 2: fine-tune with the ORIGINAL trainer, only the data source swapped
# --------------------------------------------------------------------------- #
if [[ "$STAGE" == "train" || "$STAGE" == "all" ]]; then
  echo
  echo "--- fine-tuning on the MJWarp domain ---"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  DRY RUN: would run flow_libero_unet_qwen.py with LIBERO_HF_LOCAL=$DATASET_ROOT"
    exit 0
  fi
  # Deliberately the upstream trainer: the flow-matching loss, windowing,
  # normalization and checkpoint format stay bit-identical. Only LIBERO_HF_LOCAL
  # differs. Re-implementing the loop is how this project has been bitten before.
  cd "$FLOW_REPO"
  LIBERO_HF_LOCAL="$DATASET_ROOT" \
  MUJOCO_GL=osmesa \
  LIBERO_ROOT="$PROJECT_ROOT/LIBERO" \
  PYTHONPATH="$PROJECT_ROOT/LIBERO:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "$RUNTIME_PYTHON" -u examples/flow_libero_unet_qwen.py \
    --save_cp --cp_name "$CP_NAME" \
    --resume_cp "$RESUME_CP" \
    --batchsize "$BATCHSIZE" \
    --num_epochs "$EPOCHS" --scheduler_num_epochs "$EPOCHS" \
    --num_workers "$NUM_WORKERS" --prefetch_factor 4 \
    --text_max_len "$TEXT_MAX_LEN" \
    --save_latest_interval 5 \
    --seed "$SEED"
fi

cat <<'NOTE'

Next, in order:
  1. MJWarp closed loop at N>=384 (primary gate now):
       RUNGS="L4" NUM_WORLDS=384 CHECKPOINT=<new cp> \
         bash scripts/run_success_attribution_ladder.sh
     Compare against the SAME checkpoint's pre-finetune L4, paired by init state.
  2. CPU strict four suites as the TRANSFER test, not the reference. A drop here is
     expected and acceptable; the question is how large.
  3. Only then consider stage-2 domain randomization, measured against this baseline.

Do not compare the new checkpoint's CPU strict against cp800/cp1400 and call a
regression a failure -- the objective changed.
NOTE
