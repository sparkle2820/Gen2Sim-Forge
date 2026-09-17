#!/usr/bin/env bash
id="$1"; : "${WORK:?}"; : "${REG:?}"; : "${RUN:?}"
mkdir -p "$WORK/in/$id" "$REG/$id"
ln -sf <lxc>/embodied-data/archives/ycb/google_16k/${id}_google_16k.tgz "$WORK/in/$id/"
start=$(date +%s)
cd <lxc>/cwmj-horizontal && timeout 2700 nice -n 10 env -u PYTHONPATH <lxc>/venvs/cwmj-assets/bin/python pipeline/assets/ingest_ycb.py \
  --ycb-root "$WORK/in/$id" --work "$WORK" --registry "$REG/$id/registry.json" --identity-ledger "$REG/$id/identity_ledger.json" \
  --out "$REG/$id/manifest.json" > "$RUN/logs/ingest/$id.log" 2>&1
rc=$?; echo -e "$id\t$rc\t$(( $(date +%s) - start ))\t$(grep -E 'ingested .*failures' "$RUN/logs/ingest/$id.log" | tail -1)"
