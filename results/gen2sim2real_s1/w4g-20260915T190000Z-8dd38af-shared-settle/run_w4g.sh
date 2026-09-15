#!/bin/bash
# Five separate processes: two on the current settle path, one that writes the
# shared settled state, two that restore it. Separate processes are the point --
# W3 showed settle() is reproducible inside a process and not between them.
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
cd /root
rm -f /root/w4g_cache.npz
for spec in "settle:w4g_settle_A" "settle:w4g_settle_B" "write:w4g_write" \
            "cached:w4g_cached_A" "cached:w4g_cached_B"; do
  mode="${spec%%:*}"; out="${spec##*:}"
  echo "=== $mode -> $out ==="
  python /root/w4g_pairing.py --mode "$mode" --episodes 32 --task-id 7 \
      --cache /root/w4g_cache.npz --out "/root/$out.json" > "/root/$out.log" 2>&1
  echo "exit=$? ; last lines:"; tail -3 "/root/$out.log"
done
echo "=== margins ==="
python /root/w4g_margin.py /root/w4g_settle_A.json /root/w4g_settle_B.json
echo
python /root/w4g_margin.py /root/w4g_cached_A.json /root/w4g_cached_B.json
echo
python /root/w4g_margin.py /root/w4g_write.json /root/w4g_cached_A.json
