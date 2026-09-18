#!/usr/bin/env bash
TS=$(cat <lxc>/embodied-data/scratch/h1a2.ts); RUN=<lxc>/horizontal_runs/h1a2-$TS
DER=<lxc>/embodied-data/derived/ycb/h1a2-$TS; REG=<lxc>/embodied-data/registry/ycb-h1a2-$TS
export RUN
for spec in "thin:thin_wall:$RUN/ids-thin.txt" "complex:complex_rigid:$RUN/ids-complex.txt"; do
  CH=${spec%%:*}; rest=${spec#*:}; PROFILE=${rest%%:*}; IDS=${rest#*:}
  export WORK=$DER/$CH REG=$REG/$CH CH PROFILE
  echo "=== channel $CH profile=$PROFILE start $(date -u +%H:%M:%S) ==="
  xargs -a "$IDS" -P 6 -I{} $RUN/ingest_one.sh {} "$PROFILE" > $RUN/logs/G-status-$CH.tsv 2>&1
  echo "=== channel $CH done $(date -u +%H:%M:%S) lines=$(wc -l < $RUN/logs/G-status-$CH.tsv) ==="
done
echo "ALL_CHANNELS_DONE"
