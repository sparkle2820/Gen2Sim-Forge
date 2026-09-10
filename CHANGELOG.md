# CHANGELOG

The only history-bearing working document (see `CLAUDE.md`, "Working
documents"). Each round adds its new changes and removes entries confirmed
obsolete. Durable evidence lives in `results/*/decision.md` and the `docs`
branch; this file records what moved.

## 2026-09-09

### Stage1 B / R1 — unlit conditioning; A04 clears the MAE gate

- **Mechanism confirmed by intervention.** Changing only the prompt image's
  lighting moved A04's generated baseColor 116.1 → 252.3 (albedo 225.3) and its
  render 40.1 → 86.7 (target 78.1). MAE max 44.04 → **12.57, gate ≤13.553
  PASS**; histogram intersection 0.107 → 0.689 (gate 0.90). The earlier
  baked-lighting attribution is no longer inferred.
- **Recipe, validated:** `<headlight ambient="1 1 1" diffuse="0 0 0"
  specular="0 0 0"/>` makes a MuJoCo render reproduce the albedo (A04 1.013×,
  A01 0.958×). Written outside the frozen run_dir; gates, cameras, seed and the
  comparison target unchanged.
- `--reference-dir` / `--reference-lighting` select and record the prompt
  image's lighting; the default path is unchanged.
- **A01's failure is structural, not photometric:** its histogram doubled
  (0.173 → 0.317) while the logo stayed unreadable, and its MAE went 25.43 →
  28.64 as it crossed from too dark to too bright against a 3.058 gate.
- **Open:** both baseColors now overshoot the albedo (A04 1.12×, A01 1.10×,
  with A04's 252.3 near the 8-bit ceiling). Cause unlocated; this is why the
  histogram gate still fails.
- Evidence: `results/gen2sim2real_s1/stage1b-20260909T133603Z-ae4329c-unlit/`.

### Stage1 B — first passing generation samples (`ae4329c`)

- **Root cause found and fixed:** `canonical.obj` reaches TRELLIS.2 unwelded
  (`V == 3F`: A01 48711/16237, A04 49932/16644), so no edge is shared, the
  manifold-edge count is 0, and CuMesh launches a zero-sized grid at
  `connectivity.cu:714` → `cudaErrorInvalidConfiguration` (9) at line 721.
  `weld_for_cumesh` in `pipeline/appearance/stage1b_texturing.py` merges
  coincident vertices first (A01 → 23661, A04 → 24730 manifold edges), asserts
  the bounding box is unchanged, and fails closed if the count is still 0.
- **Hypothesis falsified:** the `ef89037` guess that xformers caused the crash
  (upstream #89). A01/A04 hit the identical error under flash-attn, with
  generation time changing (A04 91.0 s → 45.5 s) and the error not.
- **Verdict:** geometry gates PASS (IoU 1.0, edge p95 0.0 px, bbox error
  ~1e-9 m, face count in == out); appearance gates FAIL (MAE 39.6 / 15.0 against
  13.553 / 3.058; histogram intersection 0.107 / 0.173 against 0.90).
- **Two distinct failure modes, separated by visual inspection:** A04 recovers
  the identity and is ~2× too dark (channel ratios 1.95/1.93/2.00 — sRGB/linear
  gamma mismatch suspected, **unchecked**); A01 is a genuine fidelity failure
  (logo text unreadable).
- **Methodology debt recorded:** masked MAE and histogram intersection have no
  invariance to a global photometric shift, so they score A04 below the
  identity-swap negative control (~0.2). Gates stay frozen; any brightness-
  invariant metric is diagnostic only.
- **Checked upstream:** TRELLIS.2's texturing pipeline takes a single
  conditioning image. `run()` accepts one `Image.Image`; `get_cond`'s
  `list[Image.Image]` is the `torch.stack` batching path; v1's
  `run_multi_image` is gone. Geometry conditioning comes from the mesh via
  `encode_shape_slat`.
- Evidence: `results/gen2sim2real_s1/stage1b-20260909T122521Z-ef89037/`.

### Working agreement

- `CLAUDE.md` gained a "Claude operating contract" parallel to `AGENTS.md`'s
  Codex contract: language, skill routing, interaction, replies/evidence, and
  working documents; plus per-host network facts under "Interfaces on this
  machine".
- This file.

### INDEX.md regenerated (`6b3dc35`)

- `classify_scripts.py --write` added the seven `stage1a_*` / `stage1b` modules
  and corrected the import counts they drive (`appearance/` 7 → 14). Verified on
  the local checkout: `render_index(classify())` is byte-identical to the
  committed file, so `test_index_matches_the_directory` is green.

### `_modpath` bootstraps made depth-independent (`072cded`)

- Six `appearance/` modules walked to `pipeline/` with a hardcoded
  `dirname(dirname(...))` — the form the 2026-09-04 split broke silently. Five
  also aliased `_sys`, which `test_modpath_bootstrap` cannot parse
  (`test_modpath_bootstrap.py:73` matches literal `sys`), so their bootstrap was
  skipped and the test failed. All six now use the depth-independent
  `while os.path.basename(_p) != "pipeline"` form; no hardcoded-depth bootstrap
  remains in the repo.
- `stage1a_gs_r0.py` was passing that test while still hardcoding the depth
  (plain `sys` made it parseable) — the test catches unparseable bootstraps, not
  hardcoded depth.
- Verified on a full-tree sync to the remote: `pipeline/meta/` 132 passed (was
  6 failed / 126 passed), `pipeline/appearance/` 198 passed 2 skipped.

### A06 R1 — generated, not evaluable

- `generate` succeeded under unlit conditioning; `evaluate` cannot run:
  `conditioning/A06/proctruth/` holds 116 rgb + 116 mask and **zero** depth
  files, and `evaluate_pair` needs depth. Pre-existing gap in the frozen Stage1 A
  artifacts (`orig` for the same asset has all 232).
- Even with depth it would not be well-posed: proctruth is bluish
  ([55.5, 55.5, 67.7], std 46.4) against a neutral rebake render
  ([78.3, 80.0, 79.6], std 22.0) — two different render setups — and its MAE
  gate of 2.0 was calibrated from an untextured rebake (9.27e-05), so it encodes
  tool noise, not generation quality.
- **The overshoot is not systematic.** Scalar means, gen/albedo: A04 1.104,
  A01 1.136, **A06 0.987**. A06's conditioning is near-featureless grey
  (std 4.2) while A01/A04 carry real texture detail, which points at content
  complexity rather than a fixed gain — three points, no causal claim yet.
- A04's per-pixel regression rules out clipping, gamma and our texture write-out:
  through-origin gain 1.1014, free-fit slope 1.1005 intercept 0.09, linear RMSE
  5.44 < gamma 6.18, ratio flat across tone bands, 0.000% saturated.

### Open

- The A04 overshoot's cause is unlocated; it is why the histogram gate still
  fails.
- `ae4329c`, `1f50249`, `6b3dc35`, `586923c`, `072cded` are local; the GitHub
  remote has not received them.
- Remote test runs are only trustworthy after a full-tree rsync — the checkout
  at `/root/ConvexWarp-MJ` carries its own `.git` HEAD and drifts when single
  files are synced.
