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

### Open

- `pipeline/meta/test_modpath_bootstrap.py` has 5 failures:
  `appearance/stage1a_asset_import.py`, `stage1a_conditioning.py`,
  `stage1a_controls.py`, `stage1b_texturing.py`,
  `test_stage1a_asset_import.py` use `_modpath` with a bootstrap the static
  parser cannot resolve. Reproduced at `ef89037` in a worktree — pre-existing,
  not introduced by this round. Fix: the depth-independent form
  (`while os.path.basename(_p) != "pipeline"`).
- Both Stage1 B baseColors overshoot the albedo ~1.1× (A04 252.3 near the 8-bit
  ceiling); cause unlocated, and it is why the histogram gate still fails.
- `ae4329c`, `1f50249`, `6b3dc35` are local; the GitHub remote has not received
  them.
- The remote checkout at `/root/ConvexWarp-MJ` sits at `ef89037` with individual
  files rsync'd on top, so test runs there scan an inconsistent tree. Sync the
  whole repo before trusting a remote test result.
