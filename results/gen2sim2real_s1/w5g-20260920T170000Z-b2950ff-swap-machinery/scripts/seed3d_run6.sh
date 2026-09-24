#!/bin/bash
# D3s 的生成：与 D3h 完全相同的 6 张输入图，Seed3D 2.0，seed 42，并行提交。
cd "$(dirname "$0")"
for f in in/*.png; do
  b=$(basename "$f" .png); n=${b%_az*}
  mkdir -p out/$n
  uv run --no-project --python 3.12 python -u seed3d_gen.py --image "$f" --out out/$n --name $n --seed 42 > out/$n/gen.log 2>&1 &
done
wait
for d in out/*/; do echo "== $(basename $d)"; grep -E "task (succeeded|failed)|usage|downloaded|FAILED|create failed" $d/gen.log | cut -c1-300; done
