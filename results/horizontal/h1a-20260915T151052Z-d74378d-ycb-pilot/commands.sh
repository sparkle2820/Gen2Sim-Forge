#!/usr/bin/env bash
set -e

export H1A_TS=20260915T151052Z
export RUN=<lxc>/horizontal_runs/h1a-$H1A_TS
export ARC=<lxc>/embodied-data/archives/ycb/google_16k
export WORK=<lxc>/embodied-data/derived/ycb/h1a-$H1A_TS
export REG=<lxc>/embodied-data/registry/ycb-h1a-$H1A_TS

cd <lxc>/cwmj-horizontal

# A1 download 003_cracker_box and unpack for Pillow red check
curl -fsS -m 300 -O https://ycb-benchmarks.s3.amazonaws.com/data/google/003_cracker_box_google_16k.tgz
tar -xzf 003_cracker_box_google_16k.tgz -C <lxc>/embodied-data/scratch/h1a-pil

# A2 red check environment
<lxc>/miniconda3/bin/python -m venv <lxc>/embodied-data/scratch/venv-reqcheck
<lxc>/embodied-data/scratch/venv-reqcheck/bin/pip install -q -r pipeline/requirements-assets.txt
env -u PYTHONPATH <lxc>/embodied-data/scratch/venv-reqcheck/bin/python -c 'import trimesh; m = trimesh.load("<lxc>/embodied-data/scratch/h1a-pil/003_cracker_box/google_16k/textured.obj", force="mesh", process=False); print(len(m.vertices))'

# B download all five YCB archives
for id in 005_tomato_soup_can 024_bowl 025_mug 037_scissors; do
  curl -fsS -m 300 -O "https://ycb-benchmarks.s3.amazonaws.com/data/google/${id}_google_16k.tgz"
done
find . -maxdepth 1 -type f -name '*_google_16k.tgz' -print0 | sort -z | xargs -0 sha256sum > /tmp/sums.h1a
mv /tmp/sums.h1a SHA256SUMS

# C extract and CoACD pre-run
for id in 003_cracker_box 005_tomato_soup_can 024_bowl 025_mug 037_scissors; do
  mkdir -p "$WORK/extracted/$id"
  tar -xzf "$ARC/${id}_google_16k.tgz" -C "$WORK/extracted/$id"
done
ARGS=$(cat "$RUN/logs/C2-coacd-args.txt")
for id in 003_cracker_box 005_tomato_soup_can 024_bowl 025_mug 037_scissors; do
  OBJ=$(find "$WORK/extracted/$id" -name textured.obj | head -1)
  nohup nice -n 10 env -u PYTHONPATH <lxc>/venvs/cwmj-assets/bin/python pipeline/assets/coacd_asset_pipeline.py \
    --input "$OBJ" --output-root "$WORK/coacd/$id" $ARGS \
    > "$RUN/logs/C2-coacd-$id.log" 2>&1 &
done

# D ingest gates 1-7
for id in 003_cracker_box 005_tomato_soup_can 024_bowl 025_mug 037_scissors; do
  mkdir -p "$WORK/in/$id"
  ln -sf "$ARC/${id}_google_16k.tgz" "$WORK/in/$id/"
  timeout 1800 env -u PYTHONPATH <lxc>/venvs/cwmj-assets/bin/python pipeline/assets/ingest_ycb.py \
    --ycb-root "$WORK/in/$id" --work "$WORK" \
    --registry "$REG/registry.json" --identity-ledger "$REG/identity_ledger.json" \
    --out "$REG/$id.manifest.json" > "$RUN/logs/D-ingest-$id.log" 2>&1
done

# F read-only
conda env list
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
