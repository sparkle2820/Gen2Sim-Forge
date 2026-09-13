#!/bin/bash
P=/root/miniconda3/envs/openvla-oft/lib/python3.10/site-packages/mujoco_warp/_src
echo "=== atomic ops per file (solver / collision / constraint) ==="
for f in "$P"/*.py; do
  n=$(grep -c "wp.atomic_add\|wp.atomic_sub\|wp.atomic_min\|wp.atomic_max" "$f" 2>/dev/null)
  if [ "$n" -gt 0 ]; then printf "  %-34s %s\n" "$(basename "$f")" "$n"; fi
done
echo
echo "=== CUDA graph capture used for the step? ==="
grep -rn "capture_begin\|capture_launch\|ScopedCapture\|wp.capture" "$P"/*.py | head -8
echo
echo "=== does render() allocate per call? ==="
sed -n '640,700p' "$P/render.py" | grep -n "wp.zeros\|wp.empty\|wp.launch\|fill_\|synchronize" | head -20
