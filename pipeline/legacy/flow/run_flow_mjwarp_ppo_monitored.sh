#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python}
FLOW_ROOT=${FLOW_ROOT:-"$(cd "$ROOT/.." && pwd)/flow_matching"}
CHECKPOINT=${CHECKPOINT:-}
RUN_ROOT=${RUN_ROOT:-"$ROOT/runs_flow_mjwarp"}
RUN_TAG=${RUN_TAG:-"flow_mjwarp_$(date +%Y%m%d_%H%M%S)"}
RUN_DIR="$RUN_ROOT/$RUN_TAG"
WATCH_LOG="$RUN_ROOT/$RUN_TAG.watch.log"
TRAIN_LOG="$RUN_ROOT/$RUN_TAG.log"
SMOKE_LOG="$RUN_ROOT/$RUN_TAG.preflight.log"
GRAPH_LOG="$RUN_ROOT/$RUN_TAG.graph_gate.log"
DEMO_LOG="$RUN_ROOT/$RUN_TAG.demo_gate.log"

SUITE=${SUITE:-libero_spatial}
TASK_ID=${TASK_ID:-0}
WORLDS=${WORLDS:-64}
PREFLIGHT_WORLDS=${PREFLIGHT_WORLDS:-16}
MACRO_ROLLOUT_LEN=${MACRO_ROLLOUT_LEN:-2}
ACTION_HORIZON=${ACTION_HORIZON:-8}
MAX_EPISODE_STEPS=${MAX_EPISODE_STEPS:-220}
SETTLE_STEPS=${SETTLE_STEPS:-10}
CONTROL_FREQ=${CONTROL_FREQ:-20}
ITERS=${ITERS:-1000}
PPO_EPOCHS=${PPO_EPOCHS:-1}
MINIBATCHES=${MINIBATCHES:-2}
CRITIC_WARMUP_ITERS=${CRITIC_WARMUP_ITERS:-10}
INFERENCE_STEPS=${INFERENCE_STEPS:-16}
FLOW_INTEGRATION_DTYPE=${FLOW_INTEGRATION_DTYPE:-bfloat16}
FLOW_LR=${FLOW_LR:-1e-8}
CRITIC_LR=${CRITIC_LR:-3e-4}
LOGSTD_LR=${LOGSTD_LR:-1e-4}
INIT_LOGSTD=${INIT_LOGSTD:--2.5}
ACTION_MEAN_EPS=${ACTION_MEAN_EPS:-1e-6}
GAMMA=${GAMMA:-0.99}
GAE_LAMBDA=${GAE_LAMBDA:-0.95}
CLIP=${CLIP:-0.01}
SEED=${SEED:-0}
TARGET_KL=${TARGET_KL:-0.005}
KL_PROBE_SIZE=${KL_PROBE_SIZE:-0}
OSC_MATRIX_DAMPING=${OSC_MATRIX_DAMPING:-1e-4}
SOLVER_ITERATIONS=${SOLVER_ITERATIONS:-20}
LS_ITERATIONS=${LS_ITERATIONS:-4}
MODEL_SEED=${MODEL_SEED:-0}
NULLSPACE_REFERENCE=${NULLSPACE_REFERENCE:-cpu_robosuite}
INITIAL_POSE_REFERENCE=${INITIAL_POSE_REFERENCE:-cpu_robosuite}
MJWARP_COMPATIBILITY=${MJWARP_COMPATIBILITY:-strict}
COACD_OUTPUT=${COACD_OUTPUT:-}
COACD_BODIES=${COACD_BODIES:-}
COACD_ASSET=${COACD_ASSET:-}
COACD_TRANSLATION=${COACD_TRANSLATION:-"0 0 0"}
KL_HARD_LIMIT=${KL_HARD_LIMIT:-0.02}
SATURATION_HARD_LIMIT=${SATURATION_HARD_LIMIT:-0.95}
MAX_POLICY_REJECTION_STREAK=${MAX_POLICY_REJECTION_STREAK:-5}
CON=${CON:-1024}
JAC=${JAC:-1600}
SAVE_EVERY=${SAVE_EVERY:-10}
KEEP_EVERY=${KEEP_EVERY:-100}
WATCH_INTERVAL=${WATCH_INTERVAL:-5}
GPU=${GPU:-}
DEVICE=${DEVICE:-cuda}
RESUME=${RESUME:-}
USE_CUDA_GRAPH=${USE_CUDA_GRAPH:-1}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
RUN_DEMO_GATE=${RUN_DEMO_GATE:-0}
RUNTIME_CHECK_ONLY=${RUNTIME_CHECK_ONLY:-0}
DEMO_IDS=${DEMO_IDS:-0,1,2,3,4}
DEMO_WORLDS=${DEMO_WORLDS:-32}
DEMO_MIN_WORLD_SUCCESS=${DEMO_MIN_WORLD_SUCCESS:-0.9}

if [[ -z "$CHECKPOINT" ]]; then
  echo "CHECKPOINT must point to a flow_matching checkpoint" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -f "$FLOW_ROOT/examples/mjwarp_flow_policy.py" ]]; then
  echo "flow adapter not found under FLOW_ROOT=$FLOW_ROOT" >&2
  exit 2
fi
if [[ -n "$RESUME" && ! -f "$RESUME" ]]; then
  echo "resume checkpoint not found: $RESUME" >&2
  exit 2
fi
if [[ -z "$RESUME" && -e "$RUN_DIR/metrics.jsonl" ]]; then
  echo "refusing to append a fresh run to existing metrics: $RUN_DIR" >&2
  exit 2
fi

coacd_args=()
if [[ -n "$COACD_OUTPUT" ]]; then
  if [[ ! -f "$COACD_OUTPUT/index.json" ]]; then
    echo "CoACD index not found: $COACD_OUTPUT/index.json" >&2
    exit 2
  fi
  if [[ -z "$COACD_BODIES" ]]; then
    echo "COACD_BODIES is required with COACD_OUTPUT" >&2
    exit 2
  fi
  if [[ "$RUN_DEMO_GATE" != 1 ]]; then
    echo "CoACD runs require RUN_DEMO_GATE=1" >&2
    exit 2
  fi
  read -r -a coacd_body_array <<<"$COACD_BODIES"
  read -r -a coacd_translation_array <<<"$COACD_TRANSLATION"
  if [[ ${#coacd_translation_array[@]} -ne 3 ]]; then
    echo "COACD_TRANSLATION must contain exactly three values" >&2
    exit 2
  fi
  coacd_args=(
    --coacd_output "$COACD_OUTPUT"
    --coacd_bodies "${coacd_body_array[@]}"
    --coacd_translation "${coacd_translation_array[@]}"
  )
  if [[ -n "$COACD_ASSET" ]]; then
    coacd_args+=(--coacd_asset "$COACD_ASSET")
  fi
elif [[ -n "$COACD_BODIES" || -n "$COACD_ASSET" ]]; then
  echo "COACD_OUTPUT is required when other CoACD settings are present" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT"
exec >>"$WATCH_LOG" 2>&1
cd "$ROOT"

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
if [[ -d "$ROOT/LIBERO" ]]; then
  export PYTHONPATH="$ROOT/scripts:$ROOT/LIBERO:${PYTHONPATH:-}"
else
  export PYTHONPATH="$ROOT/scripts:${PYTHONPATH:-}"
fi

echo "[$(date -Is)] runner started: suite=$SUITE task=$TASK_ID worlds=$WORLDS gpu=${GPU:-current} coacd=${COACD_OUTPUT:-off}"
"$PYTHON" - "$FLOW_ROOT" <<'PY'
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from packaging.version import Version

flow_root = Path(sys.argv[1]).expanduser().resolve()
modules = {
    "torch": "torch",
    "torchvision": "torchvision",
    "zarr": "zarr",
    "diffusers": "diffusers",
    "transformers": "transformers",
    "peft": "peft",
    "h5py": "h5py",
    "mujoco": "mujoco",
    "warp-lang": "warp",
    "mujoco-warp": "mujoco_warp",
    "robosuite": "robosuite",
    "libero": "libero",
}
failures = []
for distribution, module in modules.items():
    try:
        import_module(module)
    except Exception as exc:
        failures.append(f"{distribution} ({type(exc).__name__}: {exc})")
if failures:
    raise SystemExit(
        "Flow+MJWarp runtime dependency preflight failed under "
        f"{sys.executable}: " + "; ".join(failures)
    )

# These are compatibility floors validated by the Flow-Qwen/MJWarp smoke run.
# Upper bounds reject major-version changes that have not passed the same gates.
bounds = {
    "torch": ("2.5.1", "3"),
    "torchvision": ("0.20.1", "1"),
    "zarr": ("2.18", "3"),
    "diffusers": ("0.36", "1"),
    "transformers": ("4.57.1", "5"),
    "peft": ("0.18.1", "1"),
    "mujoco": ("3.9", "4"),
    "warp-lang": ("1.14", "2"),
    "mujoco-warp": ("3.10.0.2", "4"),
}
resolved = {}
for distribution, (minimum, maximum) in bounds.items():
    try:
        raw = version(distribution)
    except PackageNotFoundError as exc:
        raise SystemExit(f"missing distribution metadata for {distribution}") from exc
    parsed = Version(raw)
    if parsed < Version(minimum) or parsed >= Version(maximum):
        raise SystemExit(
            f"unsupported {distribution}={raw}; require >= {minimum}, < {maximum}"
        )
    resolved[distribution] = raw

adapter = flow_root / "examples" / "mjwarp_flow_policy.py"
if not adapter.is_file():
    raise SystemExit(f"Flow adapter not found: {adapter}")
sys.path.insert(0, str(adapter.parent))
try:
    import_module("mjwarp_flow_policy")
except Exception as exc:
    raise SystemExit(
        f"Flow adapter import failed under {sys.executable}: "
        f"{type(exc).__name__}: {exc}"
    ) from exc

import torch

if not torch.cuda.is_available():
    raise SystemExit("a CUDA-enabled torch build and visible GPU are required")
print(
    f"python={sys.executable} torch={resolved['torch']} cuda={torch.version.cuda} "
    f"transformers={resolved['transformers']} peft={resolved['peft']} "
    f"diffusers={resolved['diffusers']} zarr={resolved['zarr']} "
    f"mujoco-warp={resolved['mujoco-warp']}"
)
PY

if [[ "$RUNTIME_CHECK_ONLY" == 1 ]]; then
  echo "[$(date -Is)] runtime dependency preflight passed; exiting as requested"
  exit 0
fi

graph_args=()
if [[ "$USE_CUDA_GRAPH" == 1 ]]; then
  graph_args=(--cuda_graph)
fi
common_args=(
  --flow_root "$FLOW_ROOT" --checkpoint "$CHECKPOINT"
  --suite "$SUITE" --task_id "$TASK_ID"
  --macro_rollout_len "$MACRO_ROLLOUT_LEN" --action_horizon "$ACTION_HORIZON"
  --max_episode_steps "$MAX_EPISODE_STEPS" --settle_steps "$SETTLE_STEPS"
  --control_freq "$CONTROL_FREQ"
  --ppo_epochs "$PPO_EPOCHS" --minibatches "$MINIBATCHES"
  --critic_warmup_iters "$CRITIC_WARMUP_ITERS"
  --inference_steps "$INFERENCE_STEPS"
  --flow_integration_dtype "$FLOW_INTEGRATION_DTYPE" --flow_lr "$FLOW_LR"
  --critic_lr "$CRITIC_LR" --logstd_lr "$LOGSTD_LR"
  --init_logstd "$INIT_LOGSTD" --gamma "$GAMMA" --gae_lambda "$GAE_LAMBDA"
  --action_mean_eps "$ACTION_MEAN_EPS"
  --clip "$CLIP" --target_kl "$TARGET_KL"
  --kl_probe_size "$KL_PROBE_SIZE"
  --osc_matrix_damping "$OSC_MATRIX_DAMPING"
  --solver_iterations "$SOLVER_ITERATIONS" --ls_iterations "$LS_ITERATIONS"
  --model_seed "$MODEL_SEED" --nullspace_reference "$NULLSPACE_REFERENCE"
  --initial_pose_reference "$INITIAL_POSE_REFERENCE"
  --mjwarp_compatibility "$MJWARP_COMPATIBILITY"
  --seed "$SEED"
  --device "$DEVICE" --con "$CON" --jac "$JAC" --fail_on_unstable
  "${coacd_args[@]}"
  "${graph_args[@]}"
)

if [[ "$SKIP_PREFLIGHT" != 1 ]]; then
  echo "[$(date -Is)] flow action-distribution gate"
  "$PYTHON" -u scripts/test_flow_mjwarp_distribution.py \
    --action_mean_eps "$ACTION_MEAN_EPS"

  if [[ "$USE_CUDA_GRAPH" == 1 ]]; then
    echo "[$(date -Is)] split-step CUDA graph short-horizon gate"
    "$PYTHON" -u scripts/test_warp_torque_osc_graph.py \
      --suite "$SUITE" --task_id "$TASK_ID" --device "$DEVICE" \
      --matrix_damping "$OSC_MATRIX_DAMPING" \
      --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
      "${coacd_args[@]}" >"$GRAPH_LOG" 2>&1
  fi

  if [[ "$RUN_DEMO_GATE" == 1 ]]; then
    echo "[$(date -Is)] official demonstration semantic gate"
    "$PYTHON" -u scripts/test_warp_torque_osc_libero.py \
      --suite "$SUITE" --task_id "$TASK_ID" --device "$DEVICE" \
      --worlds "$DEMO_WORLDS" --demo_ids "$DEMO_IDS" \
      --matrix_damping "$OSC_MATRIX_DAMPING" \
      --model_seed "$MODEL_SEED" \
      --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
      --min_world_success_rate "$DEMO_MIN_WORLD_SUCCESS" \
      "${coacd_args[@]}" \
      "${graph_args[@]}" >"$DEMO_LOG" 2>&1
  fi

  echo "[$(date -Is)] end-to-end Flow + MJWarp update smoke"
  "$PYTHON" -u scripts/flow_mjwarp_ppo.py \
    "${common_args[@]}" --critic_warmup_iters 0 \
    --num_worlds "$PREFLIGHT_WORLDS" --iters 1 >"$SMOKE_LOG" 2>&1
  expected_updates=$((PPO_EPOCHS * MINIBATCHES))
  if ! grep -Eq "updates=$expected_updates/$expected_updates rejected=0 stop=False.*unstable=0" "$SMOKE_LOG"; then
    echo "[$(date -Is)] preflight update metrics failed; see $SMOKE_LOG"
    exit 2
  fi
fi

mkdir -p "$RUN_DIR"
resume_args=()
if [[ -n "$RESUME" ]]; then
  resume_args=(--resume "$RESUME")
fi

echo "[$(date -Is)] starting formal Flow + MJWarp run"
"$PYTHON" -u scripts/flow_mjwarp_ppo.py \
  "${common_args[@]}" --num_worlds "$WORLDS" --iters "$ITERS" \
  --save "$RUN_DIR" --save_every "$SAVE_EVERY" --keep_every "$KEEP_EVERY" \
  "${resume_args[@]}" >>"$TRAIN_LOG" 2>&1 &
train_pid=$!
trap 'kill -TERM "$train_pid" 2>/dev/null || true' EXIT INT TERM

last_iter=-1
while kill -0 "$train_pid" 2>/dev/null; do
  if ! current_iter=$(METRICS_PATH="$RUN_DIR/metrics.jsonl" \
      EXPECT_GRAPH="$USE_CUDA_GRAPH" KL_HARD_LIMIT="$KL_HARD_LIMIT" \
      EXPECT_SETTLE="$SETTLE_STEPS" EXPECT_SOLVER="$SOLVER_ITERATIONS" \
      EXPECT_LS="$LS_ITERATIONS" EXPECT_NULLSPACE="$NULLSPACE_REFERENCE" \
      EXPECT_INITIAL_POSE="$INITIAL_POSE_REFERENCE" \
      EXPECT_COMPATIBILITY="$MJWARP_COMPATIBILITY" \
      EXPECT_ACTION_MEAN_EPS="$ACTION_MEAN_EPS" \
      EXPECT_FLOW_INTEGRATION_DTYPE="$FLOW_INTEGRATION_DTYPE" \
      EXPECT_CRITIC_WARMUP="$CRITIC_WARMUP_ITERS" \
      SATURATION_HARD_LIMIT="$SATURATION_HARD_LIMIT" \
      MAX_POLICY_REJECTION_STREAK="$MAX_POLICY_REJECTION_STREAK" "$PYTHON" - <<'PY'
import json
import math
import os
from pathlib import Path

path = Path(os.environ["METRICS_PATH"])
if not path.exists() or not path.stat().st_size:
    print(-1)
    raise SystemExit
text = path.read_text()
lines = text.splitlines()
if text and not text.endswith("\n"):
    lines = lines[:-1]
if not lines:
    print(-1)
    raise SystemExit
row = json.loads(lines[-1])
assert row["pipeline"] == "flow_qwen_unet_actor+MJWarp_rollout", row
assert row["unstable_worlds"] == 0, row
assert row["updates_completed"] > 0, row
assert row["env_steps_per_second"] > 0, row
assert bool(row["cuda_graph_captured"]) == bool(int(os.environ["EXPECT_GRAPH"])), row
assert row["settle_steps"] == int(os.environ["EXPECT_SETTLE"]), row
assert row["solver_iterations"] == int(os.environ["EXPECT_SOLVER"]), row
assert row["line_search_iterations"] == int(os.environ["EXPECT_LS"]), row
assert row["nullspace_reference"] == os.environ["EXPECT_NULLSPACE"], row
assert row["initial_pose_reference"] == os.environ["EXPECT_INITIAL_POSE"], row
assert row["mjwarp_compatibility"]["mode"] == os.environ["EXPECT_COMPATIBILITY"], row
assert row["action_mean_eps"] == float(os.environ["EXPECT_ACTION_MEAN_EPS"]), row
assert row["flow_integration_dtype"] == os.environ["EXPECT_FLOW_INTEGRATION_DTYPE"], row
assert row["critic_warmup_iters"] == int(os.environ["EXPECT_CRITIC_WARMUP"]), row
if row["update_phase"] == "critic_warmup":
    assert row["policy_updates_completed"] == 0, row
    assert row["policy_updates_rejected"] == 0, row
    assert not row["flow_changed_from_start"], row
else:
    assert row["update_phase"] == "actor_critic", row
    assert row["policy_updates_completed"] + row["policy_updates_rejected"] > 0, row
assert row["max_approx_kl"] <= float(os.environ["KL_HARD_LIMIT"]), row
assert row["action_saturated_fraction"] <= float(os.environ["SATURATION_HARD_LIMIT"]), row
rejection_limit = int(os.environ["MAX_POLICY_REJECTION_STREAK"])
if rejection_limit > 0 and len(lines) >= rejection_limit:
    actor_rows = [
        json.loads(line) for line in lines
        if json.loads(line).get("update_phase") == "actor_critic"
    ]
    if len(actor_rows) >= rejection_limit:
        recent = actor_rows[-rejection_limit:]
        assert any(item["policy_updates_completed"] > 0 for item in recent), recent
for key, value in row.items():
    if isinstance(value, float):
        assert math.isfinite(value), (key, row)
print(row["iter"])
PY
  ); then
    echo "[$(date -Is)] watchdog rejected metrics; terminating PID $train_pid"
    kill -TERM "$train_pid" 2>/dev/null || true
    wait "$train_pid" || true
    exit 2
  fi
  if [[ "$current_iter" != "$last_iter" && "$current_iter" != -1 ]]; then
    echo "[$(date -Is)] healthy through iter $current_iter"
    last_iter=$current_iter
  fi
  sleep "$WATCH_INTERVAL"
done

set +e
wait "$train_pid"
status=$?
set -e
trap - EXIT INT TERM
echo "[$(date -Is)] formal run exited with status $status"
exit "$status"
