# CoACD existing-result closeout archive

This directory is the final read-only aggregation of the CoACD work completed before
2026-07-27. The builder imports no CoACD module and runs no generator, simulator,
renderer, or Hausdorff calculator.

## Contents

- `asset_summary.csv` / `asset_summary.md`: one row for each of 41 canonical LIBERO object assets.
- `existing_points.csv` / `existing_points.json`: 287 complete-sweep points, 452 targeted/dynamic points, and 45 incomplete legacy inventory rows.
- `all_assets_quality_complexity_raw.png`: 41 per-asset quality-complexity panels.
- `all_assets_threshold_response_raw.png`: 41 per-asset threshold-face panels.
- `dynamic_candidates_quality_throughput.png`: high-density quality vs within-task bare-throughput panels.
- `source_manifest.json`: hashes, methodology boundaries, and provenance.
- `duplicate_manifest.csv`: exact-content duplicate audit; paths are retained for provenance.

## Rebuild

```bash
python3 \
  results/coacd_41assets/final_aggregate/build_existing_results.py
```

Running this on a different checkout path reproduces every measured value
byte-for-byte, but it also rewrites the `source_experiment`/`source_paths`
provenance strings in `existing_points.csv`/`.json` to the local absolute
path (they otherwise deliberately preserve the original generation machine's
path). Don't commit the regenerated output over the checked-in files unless
you intend to replace that provenance trail.

The plots show raw measurements only. There is no fitted curve, smoothing, or
interpolation. Red lines in the quality-complexity grid connect only measured
per-asset Pareto points. The incomplete cap-10/cap-20 sweeps are inventory rows and
are excluded from Hausdorff plots.

No archived candidate is the public/default collision set. The original LIBERO
collision assets remain the default, and this CoACD branch is closed.
