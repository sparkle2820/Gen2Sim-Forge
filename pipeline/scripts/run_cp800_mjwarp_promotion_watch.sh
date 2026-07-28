#!/usr/bin/env bash
# Wait for cp800 strict CPU evaluation, then run frozen MJWarp original/CoACD A/B.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FLOW_ROOT=${FLOW_ROOT:-"$(cd "$ROOT/.." && pwd)/flow_matching"}
CHECKPOINT=${CHECKPOINT:-"$FLOW_ROOT/checkpoints/libero/unet_qwen/cp-qwen_lora-800.pth"}
PYTHON=${PYTHON:-${RUNTIME_PYTHON:-python3}}
GPU=${GPU:-0}
POLL_SECONDS=${POLL_SECONDS:-60}
RUN_ROOT=${RUN_ROOT:-"$ROOT/runs_flow_mjwarp/cp800_frozen_promotion_20260722"}
EVAL_DONE_GLOB=${EVAL_DONE_GLOB:-"$FLOW_ROOT/logs/flow_qwen_eval_cp800_*.done"}
MIN_CPU_TASK_SR=${MIN_CPU_TASK_SR:-0.80}
MIN_CPU_OVERALL_SR=${MIN_CPU_OVERALL_SR:-0.70}
MIN_EXPERT_WORLD_SR=${MIN_EXPERT_WORLD_SR:-0.90}
SEED=${SEED:-0}
OSC_MATRIX_DAMPING=${OSC_MATRIX_DAMPING:-1e-4}
OFFICIAL_CHECK_INTERVAL=${OFFICIAL_CHECK_INTERVAL:-1}
MJWARP_COMPATIBILITY=${MJWARP_COMPATIBILITY:-strict}
SOLVER_ITERATIONS=${SOLVER_ITERATIONS:-}
LS_ITERATIONS=${LS_ITERATIONS:-}
COACD_OUTPUT=${COACD_OUTPUT:-${ARTIFACT_ROOT:-$PROJECT_ROOT/mujoco_warp_artifacts}/coacd_pareto_20260720/coacd/t0.07157_h15_d5_n40_i250_p1_pr50_r2000_v48_s0}
COACD_EXPECTED_SHA=${COACD_EXPECTED_SHA:-25c24d53ed8d5bf9f9099cc6ffc01a11ac0827440b3ff376366ac8c1ee21ef83}
COACD_TRANSLATION=${COACD_TRANSLATION:-"0 0 0.0015942"}
RUNTIME_CHECK_ONLY=${RUNTIME_CHECK_ONLY:-0}

if ! [[ "$GPU" =~ ^[0-9]+$ && "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU must be nonnegative and POLL_SECONDS must be positive" >&2
  exit 2
fi
if [[ "$RUNTIME_CHECK_ONLY" != 0 && "$RUNTIME_CHECK_ONLY" != 1 ]]; then
  echo "RUNTIME_CHECK_ONLY must be 0 or 1" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" || ! -f "$CHECKPOINT" ]]; then
  echo "missing Python or cp800 checkpoint: $PYTHON $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -f "$COACD_OUTPUT/index.json" ]]; then
  echo "missing CoACD artifact: $COACD_OUTPUT/index.json" >&2
  exit 2
fi
actual_coacd_sha=$(sha256sum "$COACD_OUTPUT/index.json" | awk '{print $1}')
if [[ "$actual_coacd_sha" != "$COACD_EXPECTED_SHA" ]]; then
  echo "CoACD SHA mismatch: $actual_coacd_sha != $COACD_EXPECTED_SHA" >&2
  exit 2
fi
command -v flock >/dev/null || {
  echo "flock is required" >&2
  exit 2
}
if [[ "$RUNTIME_CHECK_ONLY" == 1 ]]; then
  printf 'runtime contract PASS checkpoint=%s coacd_sha256=%s python=%s\n' \
    "$CHECKPOINT" "$actual_coacd_sha" "$PYTHON"
  exit 0
fi

mkdir -p "$RUN_ROOT" "$ROOT/locks"
exec 9>"$ROOT/locks/cp800_mjwarp_promotion_gpu${GPU}.lock"
if ! flock -n 9; then
  echo "another cp800 promotion watcher owns GPU $GPU" >&2
  exit 3
fi
exec >>"$RUN_ROOT/watcher.log" 2>&1
echo "[$(date -Is)] promotion watcher started checkpoint=$CHECKPOINT gpu=$GPU"

done_file=""
while [[ -z "$done_file" ]]; do
  done_file=$(compgen -G "$EVAL_DONE_GLOB" | sort | tail -n 1 || true)
  if [[ -z "$done_file" ]]; then
    sleep "$POLL_SECONDS"
  fi
done
eval_log=$(awk -F= '$1 == "evaluation_log" {print substr($0, index($0, "=") + 1)}' "$done_file")
summary_log=$(awk -F= '$1 == "summary_log" {print substr($0, index($0, "=") + 1)}' "$done_file")
if [[ "$eval_log" != /* ]]; then eval_log="$FLOW_ROOT/$eval_log"; fi
if [[ "$summary_log" != /* ]]; then summary_log="$FLOW_ROOT/$summary_log"; fi
if [[ ! -s "$eval_log" || ! -s "$summary_log" ]]; then
  echo "strict evaluation evidence missing: $eval_log $summary_log" >&2
  exit 2
fi

"$PYTHON" - "$eval_log" "$summary_log" "$RUN_ROOT/cpu_eval.json" <<'PY'
import json
import re
import sys
from pathlib import Path

eval_path, summary_path, output_path = map(Path, sys.argv[1:])
task_pattern = re.compile(
    r"task summary -->.*suite: (\S+) task_id: (\d+).*"
    r"success rate:([0-9.]+) n_test:(\d+)"
)
tasks = []
for line in eval_path.read_text(errors="replace").splitlines():
    match = task_pattern.search(line)
    if match:
        tasks.append({
            "suite": match.group(1),
            "task_id": int(match.group(2)),
            "success_rate": float(match.group(3)),
            "trials": int(match.group(4)),
        })
if len(tasks) != 40:
    raise SystemExit(f"strict eval log must contain 40 task summaries, got {len(tasks)}")
summary = {}
for line in summary_path.read_text().splitlines():
    match = re.fullmatch(r"(libero_spatial|libero_object|libero_goal|libero_10|overall): ([0-9.]+)", line)
    if match:
        summary[match.group(1)] = float(match.group(2))
required = {"libero_spatial", "libero_object", "libero_goal", "libero_10", "overall"}
if set(summary) != required:
    raise SystemExit(f"strict summary is incomplete: {summary}")
task0 = next(
    item for item in tasks
    if item["suite"] == "libero_spatial" and item["task_id"] == 0
)
payload = {
    "evaluation_log": str(eval_path),
    "summary_log": str(summary_path),
    "strict_summary": summary,
    "libero_spatial_task0": task0,
    "tasks": tasks,
}
temporary = output_path.with_name(output_path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(output_path)
print(json.dumps(payload["strict_summary"], sort_keys=True))
print(json.dumps(task0, sort_keys=True))
PY

cpu_task_sr=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["libero_spatial_task0"]["success_rate"])' "$RUN_ROOT/cpu_eval.json")
if ! "$PYTHON" - "$cpu_task_sr" "$MIN_CPU_TASK_SR" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)
PY
then
  printf '{"status":"not_promoted","reason":"cpu_task0_below_gate","actual":%s,"minimum":%s}\n' \
    "$cpu_task_sr" "$MIN_CPU_TASK_SR" >"$RUN_ROOT/not_promoted.json"
  echo "[$(date -Is)] CPU spatial task 0 did not meet the frozen-promotion gate"
  exit 0
fi

while nvidia-smi -i "$GPU" --query-compute-apps=pid \
  --format=csv,noheader,nounits 2>/dev/null | grep -q '[0-9]'; do
  sleep "$POLL_SECONDS"
done

export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONPATH="$ROOT/scripts:$ROOT/LIBERO:${PYTHONPATH:-}"
cd "$ROOT"

read -r -a coacd_translation_args <<<"$COACD_TRANSLATION"
if [[ ${#coacd_translation_args[@]} -ne 3 ]]; then
  echo "COACD_TRANSLATION must contain three values" >&2
  exit 2
fi
coacd_args=(
  --coacd_output "$COACD_OUTPUT"
  --coacd_bodies akita_black_bowl_1_main akita_black_bowl_2_main
  --coacd_translation "${coacd_translation_args[@]}"
)

echo "[$(date -Is)] running original collision Graph/expert gates"
"$PYTHON" -u scripts/test_warp_torque_osc_graph.py \
  --suite libero_spatial --task_id 0 --device cuda \
  --matrix_damping "$OSC_MATRIX_DAMPING" \
  >"$RUN_ROOT/original.graph_gate.log" 2>&1
"$PYTHON" -u scripts/test_warp_torque_osc_libero.py \
  --suite libero_spatial --task_id 0 --device cuda --cuda_graph \
  --worlds 8 --demo_ids 0,1,2,3,4 \
  --min_world_success_rate "$MIN_EXPERT_WORLD_SR" \
  --matrix_damping "$OSC_MATRIX_DAMPING" \
  >"$RUN_ROOT/original.demo_gate.log" 2>&1

echo "[$(date -Is)] running v48 collision Graph/expert gates"
"$PYTHON" -u scripts/test_warp_torque_osc_graph.py \
  --suite libero_spatial --task_id 0 --device cuda \
  --matrix_damping "$OSC_MATRIX_DAMPING" "${coacd_args[@]}" \
  >"$RUN_ROOT/v48.graph_gate.log" 2>&1
"$PYTHON" -u scripts/test_warp_torque_osc_libero.py \
  --suite libero_spatial --task_id 0 --device cuda --cuda_graph \
  --worlds 8 --demo_ids 0,1,2,3,4 \
  --min_world_success_rate "$MIN_EXPERT_WORLD_SR" \
  --matrix_damping "$OSC_MATRIX_DAMPING" "${coacd_args[@]}" \
  >"$RUN_ROOT/v48.demo_gate.log" 2>&1

run_frozen() {
  local variant=$1
  local worlds=$2
  local output="$RUN_ROOT/${variant}_n${worlds}.json"
  local log="$RUN_ROOT/${variant}_n${worlds}.log"
  local -a variant_args=()
  local -a solver_args=()
  if [[ -n "$SOLVER_ITERATIONS" ]]; then
    solver_args+=(--solver_iterations "$SOLVER_ITERATIONS")
  fi
  if [[ -n "$LS_ITERATIONS" ]]; then
    solver_args+=(--ls_iterations "$LS_ITERATIONS")
  fi
  if [[ "$variant" == v48 ]]; then
    variant_args=(
      "${coacd_args[@]}"
      --expected_collision_sha256 "$COACD_EXPECTED_SHA"
    )
  fi
  if [[ -s "$output" ]]; then
    echo "[$(date -Is)] keeping completed $output"
    return
  fi
  echo "[$(date -Is)] frozen run variant=$variant worlds=$worlds"
  "$PYTHON" -u scripts/flow_mjwarp_frozen_eval.py \
    --flow_root "$FLOW_ROOT" --checkpoint "$CHECKPOINT" \
    --expected_source_epoch 800 --suite libero_spatial --task_id 0 \
    --num_worlds "$worlds" --settle_steps 10 --max_episode_steps 220 \
    --action_horizon 8 --inference_steps 16 --seed "$SEED" \
    --osc_matrix_damping "$OSC_MATRIX_DAMPING" --cuda_graph \
    --official_check_interval "$OFFICIAL_CHECK_INTERVAL" \
    --mjwarp_compatibility "$MJWARP_COMPATIBILITY" \
    --output "$output" "${solver_args[@]}" "${variant_args[@]}" >"$log" 2>&1
}

run_frozen original 50
run_frozen v48 50
run_frozen original 384
run_frozen v48 384

"$PYTHON" - \
  "$RUN_ROOT/cpu_eval.json" \
  "$RUN_ROOT/original_n50.json" "$RUN_ROOT/v48_n50.json" \
  "$RUN_ROOT/original_n384.json" "$RUN_ROOT/v48_n384.json" \
  "$RUN_ROOT/comparison.json" "$MIN_CPU_TASK_SR" "$MIN_CPU_OVERALL_SR" <<'PY'
import json
import math
import sys
from pathlib import Path

cpu_path, raw50_path, v4850_path, raw384_path, v48384_path, output_path = map(Path, sys.argv[1:7])
min_task, min_overall = map(float, sys.argv[7:9])
cpu = json.loads(cpu_path.read_text())
raw50, v4850, raw384, v48384 = [
    json.loads(path.read_text())
    for path in (raw50_path, v4850_path, raw384_path, v48384_path)
]
runs = (raw50, v4850, raw384, v48384)
for run in runs:
    assert run["policy_update_mode"] == "frozen_no_optimizer_no_backward", run
    assert run["optimizer_constructed"] is False, run
    assert run["frozen_parameter_probe_max_delta"] == 0.0, run
    assert run["cuda_graph_captured"] is True, run
    assert not run["unstable_worlds"], run
    assert run["source_epoch"] == 800, run
    assert run["source_checkpoint_sha256"] == raw50["source_checkpoint_sha256"], run
for raw, coacd in ((raw50, v4850), (raw384, v48384)):
    for key in ("seed", "num_worlds", "settle_steps", "max_episode_steps", "action_horizon", "inference_steps", "official_check_interval", "init_state_indices"):
        assert raw[key] == coacd[key], (key, raw[key], coacd[key])

def metrics(raw, coacd):
    raw_success = raw["official_successes"]
    coacd_success = coacd["official_successes"]
    trials = raw["official_trials"]
    raw_by_world = raw["official_success_by_world"]
    coacd_by_world = coacd["official_success_by_world"]
    return {
        "trials": trials,
        "original_successes": raw_success,
        "coacd_successes": coacd_success,
        "success_rate_delta": coacd_success / trials - raw_success / trials,
        "original_only_successes": sum(a and not b for a, b in zip(raw_by_world, coacd_by_world)),
        "coacd_only_successes": sum(b and not a for a, b in zip(raw_by_world, coacd_by_world)),
        "allocated_throughput_ratio": coacd["allocated_control_world_steps_per_second"] / raw["allocated_control_world_steps_per_second"],
        "active_throughput_ratio": coacd["active_control_world_steps_per_second"] / raw["active_control_world_steps_per_second"],
        "end_to_end_throughput_ratio": coacd["end_to_end_allocated_control_world_steps_per_second"] / raw["end_to_end_allocated_control_world_steps_per_second"],
    }

n50 = metrics(raw50, v4850)
n384 = metrics(raw384, v48384)
noninferior50 = n50["coacd_successes"] >= n50["original_successes"] - max(2, math.ceil(0.05 * n50["trials"]))
noninferior384 = n384["coacd_successes"] >= n384["original_successes"] - math.ceil(0.05 * n384["trials"])
throughput_no_regression = min(n50["allocated_throughput_ratio"], n384["allocated_throughput_ratio"]) >= 0.95
throughput_improved = min(n50["allocated_throughput_ratio"], n384["allocated_throughput_ratio"]) >= 1.03
cpu_task_sr = cpu["libero_spatial_task0"]["success_rate"]
cpu_overall = cpu["strict_summary"]["overall"]
raw_pipeline_consistent = raw50["official_success_rate"] >= cpu_task_sr - 0.10
payload = {
    "format_version": 1,
    "checkpoint_sha256": raw50["source_checkpoint_sha256"],
    "source_epoch": 800,
    "cpu_official": cpu["strict_summary"],
    "cpu_spatial_task0_success_rate": cpu_task_sr,
    "n50": n50,
    "n384": n384,
    "gates": {
        "cpu_task0_meets_threshold": cpu_task_sr >= min_task,
        "cpu_overall_meets_threshold": cpu_overall >= min_overall,
        "original_mjwarp_within_10pp_of_cpu_task0": raw_pipeline_consistent,
        "coacd_success_noninferior_n50": noninferior50,
        "coacd_success_noninferior_n384": noninferior384,
        "coacd_full_pipeline_throughput_no_regression": throughput_no_regression,
        "coacd_full_pipeline_throughput_improved_3pct": throughput_improved,
    },
    "pipeline_task_promotion_pass": cpu_task_sr >= min_task and raw_pipeline_consistent,
    "checkpoint_global_promotion_pass": cpu_overall >= min_overall,
    "coacd_candidate_acceptable": noninferior50 and noninferior384 and throughput_no_regression,
    "coacd_promote_as_default": noninferior50 and noninferior384 and throughput_improved,
}
temporary = output_path.with_name(output_path.name + ".tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
temporary.replace(output_path)
print(json.dumps(payload, sort_keys=True))
PY

printf 'completed_at=%s\ncomparison=%s\n' "$(date -Is)" "$RUN_ROOT/comparison.json" \
  >"$RUN_ROOT/promotion.done"
echo "[$(date -Is)] cp800 frozen promotion A/B completed"
