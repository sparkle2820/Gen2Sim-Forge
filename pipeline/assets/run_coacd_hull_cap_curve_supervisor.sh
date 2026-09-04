#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SWEEP_ROOT="${SWEEP_ROOT:-${REPO_ROOT}/runs_flow_mjwarp/coacd_hull_cap_curve}"
ASSET_PYTHON="${ASSET_PYTHON:-$(command -v python)}"
BACKGROUND_REPORT="${BACKGROUND_REPORT:-}"
CANONICAL_SOURCE_ROOT="${CANONICAL_SOURCE_ROOT:-}"
CAPS="${CAPS:-10 12 15 18 20}"
CPU_AFFINITIES="${CPU_AFFINITIES:-0-3 8-11}"
THRESHOLD="${THRESHOLD:-0.005}"
REAL_METRIC="${REAL_METRIC:-true}"
MCTS_MAX_DEPTH="${MCTS_MAX_DEPTH:-5}"
MCTS_NODES="${MCTS_NODES:-40}"
MCTS_ITERATIONS="${MCTS_ITERATIONS:-250}"
ALLOW_EXPERIMENTAL_MCTS_NODES="${ALLOW_EXPERIMENTAL_MCTS_NODES:-false}"
PREPROCESS_RESOLUTION="${PREPROCESS_RESOLUTION:-50}"
HAUSDORFF_RESOLUTION="${HAUSDORFF_RESOLUTION:-2000}"
MAX_CH_VERTEX="${MAX_CH_VERTEX:-64}"
SEED="${SEED:-0}"
NICE="${NICE:-15}"
HAUSDORFF_SAMPLES="${HAUSDORFF_SAMPLES:-5000}"
HAUSDORFF_VERTEX_SAMPLES="${HAUSDORFF_VERTEX_SAMPLES:-5000}"
HAUSDORFF_SEED="${HAUSDORFF_SEED:-0}"
POLL_SECONDS="${POLL_SECONDS:-30}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-900}"

WATCH_SCRIPT="$REPO_ROOT/scripts/run_coacd_hull_cap_curve_watch.sh"
WATCH_PID_FILE="$SWEEP_ROOT/watch.pid"
DONE_MARKER="$SWEEP_ROOT/hull_cap_curve.done"
mkdir -p "$SWEEP_ROOT"
read -r -a AFFINITY_ARRAY <<<"$CPU_AFFINITIES"
if ((${#AFFINITY_ARRAY[@]} == 0)); then
  echo "CPU_AFFINITIES must contain at least one CPU set" >&2
  exit 2
fi
case "$ALLOW_EXPERIMENTAL_MCTS_NODES" in
  true | false) ;;
  *) echo "ALLOW_EXPERIMENTAL_MCTS_NODES must be true or false" >&2; exit 2 ;;
esac
case "$REAL_METRIC" in
  true | false) ;;
  *) echo "REAL_METRIC must be true or false" >&2; exit 2 ;;
esac

exec 9>"$SWEEP_ROOT/.hull_cap_supervisor.lock"
if ! flock -n 9; then
  echo "another hull-cap supervisor owns $SWEEP_ROOT/.hull_cap_supervisor.lock" >&2
  exit 2
fi

case "$POLL_SECONDS:$HEARTBEAT_SECONDS" in
  *[!0-9:]* | :* | *:) echo "poll and heartbeat intervals must be positive integers" >&2; exit 2 ;;
esac
if (( POLL_SECONDS < 5 || HEARTBEAT_SECONDS < POLL_SECONDS )); then
  echo "invalid poll/heartbeat intervals" >&2
  exit 2
fi

log() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

watcher_pid() {
  local pid command
  if [[ -s "$WATCH_PID_FILE" ]]; then
    read -r pid <"$WATCH_PID_FILE" || true
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      command=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
      if [[ "$command" == *"run_coacd_hull_cap_curve_watch.sh"* ]]; then
        printf '%s\n' "$pid"
        return 0
      fi
    fi
  fi
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    command=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
    if [[ "$command" == *"run_coacd_hull_cap_curve_watch.sh"* ]]; then
      printf '%s\n' "$pid"
      return 0
    fi
  done < <(pgrep -f 'run_coacd_hull_cap_curve_watch[.]sh' 2>/dev/null || true)
  return 1
}

experiment_processes() {
  local pid command
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    command=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
    if [[ "$command" == *"$SWEEP_ROOT"* ]]; then
      printf '%s\n' "$pid"
    fi
  done < <(
    pgrep -f "^/[^ ]*/python[^ ]* $REPO_ROOT/scripts/coacd_(all_assets_curve|asset_pipeline|hull_cap_report)[.]py" \
      2>/dev/null || true
  )
}

apply_worker_affinity() {
  local index pid cpus
  mapfile -t workers < <(
    pgrep -f "^/[^ ]*/python[^ ]* $REPO_ROOT/scripts/coacd_asset_pipeline[.]py .*coacd_hull_cap_curve_" 2>/dev/null \
      | sort -n || true
  )
  for index in "${!workers[@]}"; do
    pid=${workers[index]}
    cpus=${AFFINITY_ARRAY[index % ${#AFFINITY_ARRAY[@]}]}
    taskset -a -pc "$cpus" "$pid" >/dev/null 2>&1 || true
  done
}

start_watcher() {
  log "restarting resumable watcher"
  (
    cd "$REPO_ROOT"
    export REPO_ROOT SWEEP_ROOT ASSET_PYTHON BACKGROUND_REPORT
    export CANONICAL_SOURCE_ROOT CAPS CPU_AFFINITIES THRESHOLD REAL_METRIC
    export MCTS_MAX_DEPTH MCTS_NODES MCTS_ITERATIONS PREPROCESS_RESOLUTION
    export ALLOW_EXPERIMENTAL_MCTS_NODES
    export HAUSDORFF_RESOLUTION MAX_CH_VERTEX SEED NICE
    export HAUSDORFF_SAMPLES HAUSDORFF_VERTEX_SAMPLES HAUSDORFF_SEED
    nohup bash "$WATCH_SCRIPT" >>"$SWEEP_ROOT/watch.supervised.log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$WATCH_PID_FILE.tmp"
    mv "$WATCH_PID_FILE.tmp" "$WATCH_PID_FILE"
  )
}

last_heartbeat=0
restart_attempts=0
log "supervisor started sweep_root=$SWEEP_ROOT"
while [[ ! -f "$DONE_MARKER" ]]; do
  now=$(date +%s)
  pid=""
  if pid=$(watcher_pid); then
    restart_attempts=0
    apply_worker_affinity
  else
    mapfile -t active < <(experiment_processes)
    if ((${#active[@]})); then
      if (( now - last_heartbeat >= HEARTBEAT_SECONDS )); then
        log "watcher absent; waiting for experiment processes: ${active[*]}"
        last_heartbeat=$now
      fi
    else
      start_watcher
      restart_attempts=$((restart_attempts + 1))
      sleep "$POLL_SECONDS"
      continue
    fi
  fi

  if (( now - last_heartbeat >= HEARTBEAT_SECONDS )); then
    mapfile -t workers < <(
      pgrep -f "^/[^ ]*/python[^ ]* $REPO_ROOT/scripts/coacd_asset_pipeline[.]py .*coacd_hull_cap_curve_" 2>/dev/null \
        | sort -n || true
    )
    log "heartbeat watcher=${pid:-none} workers=${workers[*]:-none}"
    last_heartbeat=$now
  fi
  sleep "$POLL_SECONDS"
done

log "done marker observed; supervisor exiting"
