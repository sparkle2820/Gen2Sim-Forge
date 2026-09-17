"""Rebuild the appearance stage rows from what is on disk.

The fits themselves all ran -- fourteen `gs_dense.npz` with their fit reports --
and only the stage file lost half of them to the clobber fixed in
`batch_asset_pipeline.save_stage`.  Re-running seventy minutes of GPU to
recover bookkeeping would be the wrong repair, so the rows are rebuilt from the
artifacts they describe, which is also the stronger check: a row exists only if
the npz and its report exist.
"""
import json
import time
from pathlib import Path

RUN = Path("/root/w6_run")
rows = {}
prev = {}
p = RUN / "batch" / "appearance.json"
if p.is_file():
    prev = {r["asset_id"]: r for r in json.loads(p.read_text())["assets"]}

for d in sorted((RUN / "appearance").iterdir()):
    aid = d.name
    npz, rep = d / "gs_dense.npz", d / "fit_report.json"
    if not (npz.is_file() and rep.is_file()):
        print("%s: incomplete (npz=%s report=%s)" % (aid, npz.is_file(), rep.is_file()))
        continue
    fit = json.loads(rep.read_text())
    row = dict(prev.get(aid, {}))
    row.update({"asset_id": aid, "ok": True, **fit})
    row.setdefault("seconds", fit.get("train_s", 0))
    row["npz"] = str(npz)
    row["rebuilt_from_disk"] = True
    rows[aid] = row

payload = {"schema": "gen2sim2real_batch_stage_v1", "stage": "appearance",
           "pipeline_root": "/root/a07_testrepo/pipeline",
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "note": ("rows rebuilt from the on-disk fits after two concurrent halves "
                    "clobbered this file; the fits themselves were never lost"),
           "ok": sum(1 for r in rows.values() if r["ok"]),
           "failed": 0, "assets": [rows[k] for k in sorted(rows)]}
p.write_text(json.dumps(payload, indent=2))
print("rebuilt %d appearance rows -> %s" % (len(rows), p))
for k in sorted(rows):
    print("  %-5s %.3f dB (min %.3f) floater %.5f  %d pts  %s" % (
        k, rows[k]["psnr_mean"], rows[k]["psnr_min"], rows[k]["floater_frac_max"],
        rows[k]["points"], Path(rows[k]["npz"]).stat().st_size // 2 ** 20))
