#!/usr/bin/env bash
# Four-suite LIBERO entry point.  The shared launcher compiles the public spec
# and the generated env carries its 80-world budget; no task IDs live here.
set -euo pipefail

export RLINF_GLOBAL_SPEC="${RLINF_GLOBAL_SPEC:-/root/rlinf_run/config/global_training_all_suites.json}"
STAGE_STEPS="${RLINF_GLOBAL_STAGE_STEPS:-20}"
SAVE_INTERVAL="${RLINF_GLOBAL_SAVE_INTERVAL:-10}"
[[ "$STAGE_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid stage steps: $STAGE_STEPS" >&2; exit 2; }
[[ "$SAVE_INTERVAL" =~ ^[1-9][0-9]*$ ]] || { echo "invalid save interval: $SAVE_INTERVAL" >&2; exit 2; }

if (( $# > 0 )) && [[ "$1" != *=* ]]; then
  LOG=$1
  shift
else
  LOG="/root/rlinf_run/global_all_suites_$(date +%Y%m%d_%H%M%S).log"
fi

exec /root/rlinf_run/run_global.sh "$LOG" \
  runner.max_steps="$STAGE_STEPS" \
  runner.save_interval="$SAVE_INTERVAL" \
  "$@"
