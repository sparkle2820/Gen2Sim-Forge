# CHANGELOG

## 2026-09-21

### F0 — functional-gate probe port: relay 3090 environment, batch MJWarp port, CPU alignment

- **The port calls the vertical's modules, it does not re-implement them.** `probe_batch.py` imports `grasp_harness.build_scene()` and `physics_acceptance.grasp_outcome()` and reads `DT/SETTLE/CLOSE/LIFT/HOLD/LIFT_M` from the module. Both files are vendored byte-identical under `vendored/` with their provenance, because `grasp_harness.py` is not in this repository at all (it exists only in a colleague's read-only working copy, in two different versions) and the repository's `physics_acceptance.py` is a strict subset of the colleague's (missing `NOT_APPLICABLE` and `cavity_floor_z`, which the harness imports).
- **Alignment with the CPU harness is good:** 52 of 54 asset-pose trials agree (17/18, 17/18, 18/18), and on the 15 poses where both engines PASS the object rise differs by at most 0.58 mm. The two disagreements sit on threshold conditions (finger contacts 2 -> 1 at close; slip on the tolerance line).
- **Reproducibility does not hold (C-H1 fails):** the same configuration run twice differs on all 18 poses (rise deltas 0.0002-0.44 mm) and one pose flips PASS -> FAIL. `warp.config.deterministic = RUN_TO_RUN` is not a remedy out of the box — the CCD kernel raises `Deterministic scatter buffer overflow`. The paired design has to either beat that noise floor or pin down a deterministic kernel path.
- **Throughput meets the card's target:** a 1900-step batch at `nworld=64` takes 9.1 s (< 15 s). Grouping follows the card's escape hatch: azimuth lives in the MJCF (hand pose and finger travel) so one model is compiled per azimuth, while the grasp height is injected as initial state (lift and finger joint `qpos` plus per-world `ctrl`), verified equivalent against a directly compiled CPU model.
- **Difficulty scan:** 360 trials (3 assets x 24 azimuths x 5 heights); success rates 30.8% / 57.5% / 0.0%, with 22 of 24 azimuths inside the 20-80% band. The port only reports the candidate region; F1 picks the set.
- **Two MJWarp traps found and worked around (both recorded):** `put_data(nconmax/njmax)` is *per world*, not a total (H1e's benchmark multiplied it by `nworld`, inflating capacity 64x — which is what produced its multi-object step cost and its 1.7-1.9 GB allocation failure); and `d.contact` holds the valid entries in the first `d.ncollision` slots tagged with `contact.worldid`, so reshaping by world silently mis-attributes contacts.
- `pipeline/env/` is untouched; all new code lives in the results directory.

## 2026-09-18

### H1e — part-count cap benchmark (MJWarp/GPU0), release-002 signed, rejection triage

- **42 is not a cost knee.** With `nworld=64`, one object at 1→150 collision parts costs 4.02–5.79 ms/step (1.44x across the whole range) at a flat 944 MiB peak, so a cap anywhere in that band is defensible on cost grounds. B-H1 fails (non-monotone), B-H2 holds (42→80 = 1.037x), B-H3 holds (944 MiB < 8 GiB), B-H4 fails (8 copies = 76–91x one object, not 4–8x).
- **The real step is multi-object, and it is a capacity artefact:** 4 copies ≈ 8 copies ≈ 330–390 ms/step, nearly independent of copy count and part count, and linear in `nconmax`. Gate 8's `nconmax = nworld x 512` cannot even allocate in that regime (1.7–1.9 GB single allocation fails while GPU0 is 23 GB free); 384/256/128 all run. This card used `nconmax = nworld x 256` across the board.
- **No quarantined asset is blocked by the part cap:** every one of the 24 has a ≤42-part standard product, and v3's reasons are THIN_WALL / COMPLEX_RIGID / INTERACTIVE / SIMPLE_RIGID. Raising the cap buys geometry quality for the 10 `CAP_HIT` assets, not new admissions.
- **release-002 signed** by script-parsing the owner's verdicts file (`status: SIGNED`, 44 assets = release-001's 39 + 5 released, 11 holds = 5 carried + 6 kept, `005`/`070-a`/`072-a`/`077` tagged `HOLD_PENDING_H4`, 308/308 stamp checks pass, 44+11 = 55 = triage v3's ADMITTED_STANDARD).
- **Rejections:** 4 assets are `COACD_REPAIR_REFUSED` (not 3) and `073-f_lego_duplo` is one of them; the only violation is `surface_gap_over_scale`, 0.0108–0.0158. Raising that limit to 0.01 recovers nothing, to 0.02 recovers all four with a worst-case 0.33 mm gap. `072-e_toy_airplane` fails on the same 4-vertex degenerate sliver in both runs; dropping it moves bilateral p95 by ≤0.0005 mm. `076_timer`'s local tarball is a 45-byte empty gzip — unrecoverable locally.
- `pipeline/` is untouched; the base is `77aa1ab` (the card's stated `594c429` does not exist in the repository).

## 2026-09-16

### H1b-3 — triage v3, recovery of the cap-hit assets, `048_hammer` diagnosis, release-002 draft

- Triage v3 decides the channel from the seven CPU gates alone (tags no longer quarantine anything): **55 admitted / 24 quarantined / 6 rejected**, with 33 assets moving from quarantine to admitted and **zero** moving the other way.
- Tags for later review: `C2V_INTERIOR` 27, `CAP_HIT` 10, `ARTICULATED_CANDIDATE` 5, `BBOX_INFLATION` 2. All ten `CAP_HIT` assets pass the coacd gate — hitting the 42-hull cap is not a defect.
- Gate 8 over the 11 recovery candidates: **11 PASS / 0 FAIL**, and the floor is bit-identical to H1a-4 (40.1788908765653, all four baselines identical), so the rig is stable across runs.
- `048_hammer`'s 3.136 mm inflation is **not** single-part: all six parts overhang by ~1.3 mm along z− and the largest part holds only 36.7% of the total, so D-H2 fails.
- `release-002-draft` lists 48 assets and 7 holds (`050_medium_clamp` and `059_chain` stay held as articulated), 336/336 stamp checks pass, `status: DRAFT (H1b-3)` and `signed_off` empty — nothing is signed.
- Nothing under `pipeline/` changed this card; every script lives in the results directory.

### H1a-4 — field-of-view framing with a true AABB, routing by result, gate 8 re-run

- `fit_probe_camera` now sizes the probe camera from the field of view (`--camera-fill 0.5`, `distance = diag / (2*fill*tan(fovy/2))`) using each geom's true `geom_aabb` corners instead of `geom_rbound`. `--camera-fit` is kept but deprecated and refused alongside `--camera-fill`.
- The body lookup falls back to the world child that carries geoms, so the four loadable LIBERO baselines are now framed too (`camera_body_lookup=fallback` on all four), and the floor moves from 40.954 to **40.179**. A post-render segmentation check halves the distance once when the object covers <1% of the frame; it fired only for `044_flat_screwdriver`.
- Gate 8 over the same 39 assets: **39 PASS / 0 FAIL** (H1a-3 had 1 FAIL), minimum object coverage 1.459% and minimum `cpu_std` 5.204. `044_flat_screwdriver` and `071-c_nine_hole_peg_test` both pass; B-H1–B-H6 all hold.
- `--auto-route` re-runs the standard ladder once in `thin_wall` or `complex_rigid` when it hits the 42-hull cap or exhausts, decided by the RESULT (thickness ratio <0.02 picks thin wall) rather than by any descriptor. End-to-end: `065-b_cups` → thin_wall (72 hulls FAIL), `050_medium_clamp` → complex_rigid (24 hulls FAIL), `008_pudding_box` untouched at 2 hulls.
- ycb-release-001 is updated from this run: **39 assets** in `assets` (`044_flat_screwdriver` reinstated from holds), 5 holds, `gate8: VERIFIED (H1a-4)`, and 273/273 stamp checks pass.

### H1a-3 — adaptive probe camera, corrected complex-rigid units, concavity proxy, release-001 signed

- Added `--camera-fit K` to the render gate: the probe camera moves to `max(K * object_diagonal, 0.08) m` along its original direction and `K=0` leaves every byte untouched (tested). `071-c_nine_hole_peg_test` goes from `cpu_std` 0.435 to 1.330 and PASSes; `044_flat_screwdriver` becomes the new and only FAIL at 0.934, so 3 of the 5 camera predictions hold.
- The LIBERO baselines were not reframed — their inner body is named `object`, not the file stem — so the floor stayed at exactly 40.954 and B-H4 failed; that mismatch is reported as a finding rather than tuned away.
- Complex-rigid now uses 0.02/0.01/0.005 **metres**: chosen hull counts are 16/10/8/24/79/41/27/80/80/23/30/1 (median 27), where the old 20/10/5 (metres) returned a single hull for all twelve.
- The three SIGKILLed cups all complete at P=2 with peaks of 55–59 GiB each, an order of magnitude above the 16 GiB predicted and the direct explanation for the P=6 kill.
- The hull-gap concavity proxy separates the classes (median 0.0842 for capped/exhausted vs 0.0340 otherwise) but no threshold covers ≥15/19 while flagging ≤30; the best candidates reach 12/19 (thickness ratio) and 10/19 (hull gap).
- `object_id_alias_of` lets `037_scissors` be recorded as an alias of `037-a_scissors` instead of refused; ycb-release-001 is signed with 38 assets (`044_flat_screwdriver` moved to holds) and 266/266 stamp checks pass.

### H1a-2 — gate 8 on the release set, one merged identity ledger, revised triage, two producer channels

- Ran gate 8 (MJWarp parallel stepping + CPU/MJWarp render MAE) over release-001's 39 assets with LIBERO baselines: all 39 step `finite=True`, 38 PASS / 1 FAIL (`071-c_nine_hole_peg_test`), floor 40.954 measured from `akita_black_bowl` in the same run.
- Merged the 85 per-asset H1b-2 ledgers into one fail-closed ledger: 79 merged, 6 INCOMPLETE (the six assets that never produced a manifest). Exactly one duplicate group — `037-a_scissors` and `037_scissors` share a geometry hash, visual sha and collision hash and differ only in MJCF — and the second is `REFUSED`, not silently accepted.
- Revised triage splits cause from symptom and adds a prefilter: COMPLEX_RIGID 39 / SIMPLE_RIGID 20 / THIN_WALL 19 / INTERACTIVE 7. E-H2 and E-H4 hold; E-H1 (only 12/19 at thickness ratio ≤0.05) and E-H3 (9/22 SIMPLE_RIGID) fail, both with sensitivity tables.
- Added `--coacd-profile {standard,thin_wall,complex_rigid}` to the YCB importer with `standard` byte-identical to the previous argument list (asserted by test). Thin-wall data: 8 assets reach the 0.01 rung and its median hull count is 150, so the current 42 cap does bind that class.
- The complex-rigid data is degenerate: `--real-metric` takes its threshold in the mesh's own units (metres for YCB), so 20/10/5 returns exactly one hull for all 12 assets; the usable order is 0.02/0.01/0.005.
- Review page with gate-8, duplicate-group and channel sections: `horizontal_review/h1a2-20260918T042816Z/index.html`; evidence: `results/horizontal/h1a2-20260918T042816Z-90f32c0-gate8-identity-channels/`.

### H0y — interpreter-independent gate hash, structured import rejections, review kit, release-001

- Reverted `5ad4a27` and replaced the `ast.dump`-based gate-suite hash with a canonical AST form (`pipeline/assets/gate_suite_hash.py`, scheme `canonical-ast-v1`); the frozen v3 value `78867a96…` is identical on Python 3.10.20 and 3.13.13, and `b1a490d..HEAD` plus the pre-patch worktree all canonicalise to `a28ecd2c035cae45…`.
- Gate semantics are untouched — the only `asset_gates.py` changes are the two mandated imports plus `compute_gate_suite_semantic_sha256` and `assert_gate_suite_frozen`. The new `GATE_SUITE_EQUIVALENT_STAMPS` keeps the v1/v2 stamps valid, so all 273 stamp checks across the 39 released assets pass.
- Import failures are now structured rejections (`SOURCE_DEFECT`, `COACD_REPAIR_REFUSED`, `MJCF_DEGENERATE_PART`), the CoACD cache keys on `index.json`, and the dead `CSM` import is gone. Re-running the six H1b-2 failures gives `failures: 0` on all six: `072-e_toy_airplane` and `076_timer` are rejected, the other four ingest.
- `release_001.py` writes `ycb-release-001`: 39 released, 5 held, 4 quarantine tags. `037_scissors` and `037-a_scissors` share one registry key with identical visual and collision hashes — only their MJCF differs.
- `render_coacd_asset_compare.py` takes `--background-rgb` (default light grey) applied through a segmentation pass that never touches the pixels used for metrics; a new static `results/horizontal/_review_kit/` turns review pages into radio + note forms with JSON export/import.
- `pipeline/assets` is 277 passed on 3.13 and 277 on 3.10 (from 248), including a cross-interpreter hash test that actually runs instead of skipping.

### H1b-2 — YCB full set: 85 objects ingested on the LXC and triaged into release-candidate vs quarantine

- Fetched all 85 `google_16k` archives (602.6 MB): GOT 76 / SKIP 9 / FAIL 0, zero byte-size mismatches, `SHA256SUMS` with 85 lines. Serial curl was capped at 30-45 KB/s, so the fetch ran 8-way and finished in about 25 minutes.
- Ran the standard ingest over the whole set with P=7 in 64 min 16 s; all 85 finished with rc 0 and the circuit breaker never fired (`failures != 0` on 6/85 = 7.1%, floor is 10%).
- Triage split the set into 22 `ADMITTED_STANDARD` (staging) and 63 `QUARANTINE`; largest signatures are `SANITY:c2v_interior` 22, `SANITY:part_cap_hit` 10, `COACD_FAIL:ladder_exhausted` 9, `COACD_NA:thin_wall` 7 and `ERROR:gate_failures` 6.
- Audit sample: |S| = 22 -> stratified n=15 over diagonal terciles (q1 124.227 mm, q2 192.659 mm; layers 8/7/7 -> 5/5/5, seed 20260916) plus 4 risk picks, 19 in total.
- K1, K3 and K4 hold; **K2 fails** — none of the ten `065-*` cups is `COACD_NA:thin_wall`, they land on part-cap, ladder-exhausted and gate failures instead.
- Found a reproducibility defect: re-ingesting `003_cracker_box` produces byte-identical CoACD parts in a different part order, shifting the union-based c2v p95 from 18.9027 to 18.3403 mm (-3.0%); any union-based threshold needs a fixed part order. Review pages: `horizontal_review/h1b2-20260916T160041Z/{index,problems,audit}.html`.

### H1c-3 — the `003_cracker_box` bilateral outlier is an unremoved seam wall, not a cavity

- Located the 2,532 outlier samples of `003_cracker_box`: all sit inside the visual bounding box and 99.6% are >=5 mm from its surface, so they are interior points — H1 holds, H3/H4/H5 fail.
- The outliers live on 233 union faces covering 21,255.46 mm2 (15.46% of the union surface area), and their centroids collapse onto two planes at z ~ 146.7 mm and z ~ 184.7 mm. They are full-cross-section seam walls left behind because the three CoACD parts only touch (gaps 0.0 mm and 0.0049 mm) and never overlap in volume.
- Those walls belong to the two large connected components, so the outer-shell rule cannot drop them: c2v p95 only moves 18.9027 -> 17.3503 mm (-8.21%), nowhere near the 5 mm target. The dropped "inner shells" are slivers totalling 174.677 mm2 (0.13%).
- Cross-check: the far-face area fraction separates the controls cleanly — `good`/`missing`/`box_split2`/`box_split8` are exactly 0.00%, `filled` is 31.74%, and `003_cracker_box` is 15.46%, second only to the deliberately wrong body.
- H5 fails only on `025_mug` (+5.1109%), a sampling-composition artefact after dropping slivers; `box_split2/8` stay at 1e-6 mm. matplotlib is absent, so the three-view outlier plot is emitted as Pillow PNG plus a pure-Python SVG.
- Review page: `horizontal_review/h1c3-20260916T144754Z/index.html`; evidence: `results/horizontal/h1c3-20260916T144754Z-3d33e1c-union-cavity/`.

### H1c-2 — relay data migration and corrected bilateral surface distance

- Migrated `<relay>/embodied-data` (195M, 886 files) to the new ext4 disk: `SHA_IDENTICAL` + `LINKS_IDENTICAL`, `~/embodied-data` is now a symlink to `/mnt/relaydata/embodied-data`, and the post-move smoke run reports `ingested 1 / 1; failures: 0` with all seven gates PASS.
- Rebuilt surfaces from the compiled MJCF using `MjData.geom_xmat`/`geom_xpos`, so the LIBERO `akita_black_bowl` scale and per-geom offsets are applied instead of read raw; the promoted bowl reads v2c p50 0.823504 mm.
- Removed seam faces by taking the convex union of collision parts (`manifold3d` `batch_boolean … OpType.Add`); on the known-answer samples `box_split2`/`box_split8` the new c2v p95 is 7.45e-7 mm versus 10.6239/19.9617 mm with the old method. All 11 samples use `union`, zero failed parts.
- Predicted R1–R5 up front: R1, R3, R4 and R5 hold; R2 fails. `003_cracker_box` c2v p95 falls only 22.6919 -> 18.9027 mm, still far above the 5 mm goal, with a c2v max of 31.3893 mm pointing at a few far outliers rather than general seaming.
- Flagged one bbox discrepancy: `037_scissors` z axis reads 15.671 (visual) vs 17.542 mm (collision), 11.94% over the 10% threshold.
- Review page: `horizontal_review/h1c2-20260916T133438Z/index.html`; evidence: `results/horizontal/h1c2-20260916T133438Z-6154469-distance-metric-fix/`.

### H1c-1 — thin-wall metrics: adaptive containment vs bilateral surface distance

- Corrected thickness measurement (epsilon, >2ε first hit, ±normal fallback): synthetic 1 mm/3 mm shells read 0.9978/2.9969 mm, errors 0.22%/0.10%.
- Q2 holds: YCB `024_bowl` median thickness 0.934959 mm, inside the H1c-0 transition band 0.47–1.17 mm.
- Adaptive containment (Q3) fails on the open synthetic shell (`shell_1mm_open` agreement 0.45725) while all other samples reach >=1.0; it is not a standalone fix for open boundaries.
- Bilateral surface distance separates the controls: filled/good p95 ratio 13.71 and missing/good 11.89; YCB bowl p95 4.1436 mm vs LIBERO akita 29.5086 mm.
- Review page: `horizontal_review/h1c1-20260916T130518Z/index.html`; evidence: `results/horizontal/h1c1-20260916T130518Z-28d5e5a-thin-wall-metrics/`.

### H1c-0 — thin-wall containment diagnosis and green collision overlays

- Corrected the earlier over-broad "open containers" statement in a new team_log note; LIBERO's open `akita_black_bowl` passes CoACD, while YCB `024_bowl` fails on thin-wall containment probes.
- Collision overlays now use green-screen bright green by default, with `--collision-rgba`; visual-mode images are bit-identical before/after (max abs diff 0.0 on all three views).
- P1/P3/P4/P5 hold, P2 fails: `024_bowl` wall-below-step fraction is 1.0; agreement rises 0.532→0.569→1.000→1.000 as offset falls; akita 0.999 vs YCB bowl 0.532; `003_cracker_box` is 1.000 at all offsets. The top height band has inward rate 0.4006, not the lowest.
- `plate` also falls below the 0.9 floor at 0.01 (0.866), so thin-wall sensitivity is not unique to YCB.
- Review page: `horizontal_review/h1c0-20260916T092158Z/index.html`; evidence: `results/horizontal/h1c0-20260916T092158Z-104ed7e-thin-wall-diagnosis/`.

### H1b-1b — open-container NameError fix and review page

- Fixed `ingest_one` referencing `CSM` after the ladder refactor moved the import into `_run_one_coacd`; the open-container branch raised NameError and failed whole assets (`024_bowl: ingested 0/1`).
- Added a static AST test that finds undefined names in top-level functions; red showed `ingest_one uses undefined name: ['CSM']`.
- `gates["coacd"]` now reuses the chosen ladder GateResult, so REFUSED detail is emitted exactly once; `ladder.json` stores the complete detail.
- Fresh rerun: all three assets `ingested 1 / 1; failures: 0`; `037_scissors` 0.05 FAIL -> 0.03 PASS; `003_cracker_box` 0.05 PASS; `024_bowl` 0.05 NOT_ADJUDICABLE.
- Review page: `/home/admin001/horizontal_review/h1b1b-20260916T081919Z/index.html` (rendered at 640x480 because 768 exceeds the default framebuffer).
- Evidence: `results/horizontal/h1b1b-20260916T081919Z-ea58913-open-container-fix/`.

### H1b-1 — team log, Pillow pin, and a declared CoACD threshold ladder

- Created `/root/team_log/` on LXC and copied the two planning-provided team-log files verbatim.
- Fixed Pillow as `Pillow==12.3.0` in `pipeline/requirements-assets.txt`; the fresh-environment red test was `test_ingest_duobench.py` with 2 failed, and the green run was 16 passed.
- Added a producer-side CoACD threshold ladder `0.05 -> 0.03 -> 0.02`, with a pure `run_coacd_ladder` and seven unit tests; gate logic and thresholds are unchanged.
- Real ladder run: `037_scissors` 0.05 FAIL -> 0.03 PASS; `003_cracker_box` 0.05 PASS; `024_bowl` 0.05 NOT_ADJUDICABLE and stops.
- Evidence: `results/horizontal/h1b1-20260915T165031Z-0e83e89-ladder-pillow-teamlog/`.

The only history-bearing working document (see `CLAUDE.md`, "Working
documents"). Each round adds its new changes and removes entries confirmed
obsolete. Durable evidence lives in `results/*/decision.md` and the `docs`
branch; this file records what moved.

## 2026-09-15

### H1a — YCB pilot: five objects through CPU gates 1–7

- Objects: 003_cracker_box, 005_tomato_soup_can, 024_bowl, 025_mug, 037_scissors.
- 003_cracker_box and 005_tomato_soup_can pass all seven CPU gates.
- 024_bowl and 025_mug fail `coacd` as `not adjudicable` on an open source mesh; 037_scissors fails `coacd` with normalized symmetric Hausdorff 0.02691 > 0.0265.
- Cavity probes at 30/50/70/90% height found zero CoACD parts inside both open containers.
- Pillow requirement not changed; the expected fresh-env PIL failure did not reproduce on 003_cracker_box/textured.obj.
- Evidence: `results/horizontal/h1a-20260915T151052Z-d74378d-ycb-pilot/`.

### H0x — horizontal line foundation fixes: gate-suite refreeze, `_modpath` bootstrap, INDEX

- **The gate-suite freeze never held.** `GATE_SUITE_SEMANTIC_SHA256` was written as `6a41800f…` in `b1a490d`, but that commit, `af8d6b5` and `ef3c8f2` all compute `969d14a3…`; the gate AST has not changed since `b1a490d`, so there is no semantic drift to chase. Refrozen as v2 with the computed hash. `test_asset_gates.py` collects again, and DuoBench's two `object:compile` ERRORs — the same import-time assert — are gone.
- **README step 3 runs on a fresh clone.** `source_catalog.py` and `asset_registry.py` imported `appearance_manifest` without the `_modpath` bootstrap after the 09-04 split. A subprocess test with an empty `PYTHONPATH` pins it (red before, green after).
- `INDEX.md` regenerated: `3843502` added `mjwarp_ccd_kernel_cache_guard.py` without it.
- Evidence: `results/horizontal/h0x-20260915T143109Z-ef3c8f2-foundation-fixes/`.

### W4b — 渲染耦合核验（计划 §5 第 4 步），并测出 3.13 的一处回归

- ⚠️ **在 3.13 上，只要创建过渲染上下文，物理就不再逐位可复现，而且是整个进程。**
  「创建上下文但从不调用 `refit_bvh`/`render`/`get_rgb`」已经足够：与干净 rollout 差 2.126e-05 m / 0.0779°，此后每一次关渲染的 rollout 也都不同。
  3.10.0.2 上同一组比较全部逐位相同。
  触发点是 `mjw.create_render_context`，不是 render 调用；具体是 Warp 模块/内核层的哪一处未确立。
- **S4b 的结论对 3.10.0.2 成立，不能照搬 3.13。**
  在 3.10.0.2 上本轮复现到：关渲染的 rollout 永远逐位相同，只有真正调用 render 的那一次被扰动（9.143e-05 m / 0.0469°），且不留残留。
- **S4b 的量级读数按单位重做。**
  原 `max|dqpos|` 把米与四元数分量混在一个 max 里（F09）；本轮自由关节的平移用 ‖Δp‖（米）、旋转用四元数测地角，铰链与滑动各自单列。
  旋转度量自带 3e-06 度的噪声地板（float64 在 dot≈1 附近的分辨极限），已测出并用于读数。
- ⚠️ **探针设计层面的教训：在同一进程里交替跑开/关渲染两臂，在 3.13 上不再是干净对照。**
  第一版探针正因臂序 A、B、A 而读出「关渲染也不可复现」，改成三次连续关渲染后两两逐位相同——顺序才是自变量。
- **CCD 守卫上提到 `warp_vec_env`。**
  原先只装在 `MJWarpLiberoEnv` 一个入口，任何直接建 `WarpVecEnv` 或直接用 `mujoco_warp` 的探针都没有保护；上提后全套仍 251 passed / 5 failed / 2 skipped，与基线一致。
- 证据：`results/gen2sim2real_s1/w4b-20260915T070000Z-5bf2a0a-render-coupling/`。

### W4 — 换一个有区分度的任务，两臂各跑满一个初态 bank

W3 的 20/20 对 20/20 是任务选错了，不是通路的问题：同一 checkpoint 在 `libero_10` 十个任务上从 0.30 铺到 1.00，W3 用的 t1 恰好是 1.00 的那两个之一。

- **筛选十个任务，每个 10 局，步数逐任务取该任务自己的专家演示 p90。**
  步数必须逐任务给：`mjwarp_libero_env.py:535` 的硬门禁按演示长度分布判定，统一用 288 会让 t8（p90=468）结构性不可能完成。
  结果 0.30（t8）到 1.00（t1、t5），t1 的 1.00 与 W3 的 20/20 互为佐证。
- **选 t7，因为它同时满足两个条件。**
  离天花板够远（0.70），且**被抓取的目标物体有渲染面**——t7 就是「把 alphabet soup 和 cream cheese box 放进篮子」，`cream_cheese_1` 是必抓的两个目标之一，A01 覆盖它。
  t0 成绩更居中（0.60）但落选：它与 t1 共用 LIVING_ROOM_SCENE2 的 7 物体布局，`cream_cheese_1` 在场却不被操作，换它测的是「策略对干扰物外观的敏感度」，弱一档。
- **两臂各 50 局，正好把 50 个初态 bank 条目各跑一次。**
  native 44/50 = 0.880 [0.762, 0.944]，gsplat 42/50 = 0.840 [0.715, 0.917]，差 +0.040，z=+0.58，p=0.564。
  ⚠️ 50 局/臂在 ~80% 功效下只能分辨 0.182 的差，实测差是它的四分之一，所以结论是「没有测到退化」，不是「相等」，也不是「差 4 个百分点」。
- **初态配对比 W3 干净两个量级。**
  50 个 episode 最近邻全在对角线上，对角线最大 0.00170 L2、非对角最小 0.05022，裕度 29.6 倍（W3 在老栈上是 1.34 倍）。
  W3 担心的「N 再大最近邻就不唯一」在 3.13 上不再是约束。
- **成本 +32.3%**（2445.0 s vs 1847.8 s），高于 W3 在 t1 上的 +12.6%：局数与步数都更多，31300 次 gsplat 渲染合计 548.9 s、线上往返 566.8 s。
  15650 次逐帧身份核验单值单后端，`ONSETS` 两臂皆 0。
- 证据：`results/gen2sim2real_s1/w4-20260915T060000Z-3843502-discriminating-task/`。

### W7 — 主线切到 MuJoCo 3.13 / MJWarp 3.13 / Warp 1.17

用户授权升级并裁决切换（落地计划 D2）。
先在 `conda create --clone openvla-oft` 出来的 `openvla-oft-mj313` 里做 spike，再按裁决把主线切过去；原环境 `openvla-oft` 全程未动，仍是 mujoco 3.9.0 / mujoco-warp 3.10.0.2 / warp-lang 1.14.0，作为归档基线。

- **验收是逐用例对齐，不是「跑通了」。**
  在**全新** Warp 缓存上跑 `pipeline/env` 全套：251 passed / 5 failed / 2 skipped，与 3.10.0.2 基线计数完全相同，`NEW bad on mj313 only: 0`，那 5 个失败是基线里就有的同一批。
  这条覆盖 CPU oracle 逐步 parity、质量 parity、有序 reset 扫描与区域谓词。
- **现有 OpenVLA-OFT 权重不用改。**
  W3 闭环 native 臂 20 局 20/20、gsplat 臂 20 局 20/20，`ONSETS=0`；与 3.9 栈的 `native20.json` 逐 episode 对齐，20 个最近邻全在对角线上。
  墙钟 1147.8 → 641.2 s，MJWarp 渲染 448.4 → 9.35 s（⚠️ 倍数是计时器读数，Warp 启动异步、同步点是否被搬走未验）。
- **三处绑定不兼容，两个根因，都在 MuJoCo 3.13 的 Python 绑定。**
  根因 A：pybind 枚举的 `__eq__` 对 numpy 整数返回 False，于是 `np.int32 == enum` 为真而 `np.int32 in (enum, enum)` 为假；命中 robosuite 1.4.1 两处与本仓库 `warp_libero_reward.py:477`（`close`/`turnon` 被误判为不支持的谓词）。
  根因 B：`mjData.qM` 移除、`mj_fullM` 改签名；命中 robosuite OSC 与 `test_warp_torque_osc.py`。
  robosuite 两处只在环境内打补丁并写进 `pipeline/meta/README_warp.md`，仓库两处 int 化/分版本，老栈行为不变。
- **NEWTON pivot floor 已移植到 3.13 并重新鉴定。**
  关键是拦截点：3.13 的两个公开包装都转调同一个私有工厂，替换它一处覆盖两条路径；分解循环逐行未变，仍是裸的 `wp.tile_cholesky_inplace`，变的只有尾部与小 nv kernel 的参数个数。
  尾部复用上游自己的 `_create_newton_decrement_func`，所以不触发修复的世界与 stock 逐位相同。
  `test_mjwarp_newton_pivot_floor.py` 9/9，含 nv=57 与 nv=22/24 的真实 CUDA RED/GREEN。
- ⚠️ **新增 `mjwarp_ccd_kernel_cache_guard.py`：CCD kernel 的名字会与编译出的符号错位。**
  `Kernel.get_mangled_name` 会缓存带哈希后缀的名字，而 Warp 可能在注册后重算 `kernel.hash`；CCD kernel 是 `module="unique"`，一旦两者不一致，加载的二进制里就没有这个符号，`wp_cuda_get_kernel` 打印 `named symbol not found`，随后 `meta[...]` 抛 `KeyError`。
  守卫捕获后清掉 `_mangled_name` 并 `module.mark_modified()` 重查一次，第二次仍失败就原样抛出；只改启动网格宽度的计算，不碰接触、求解器、几何、增益、奖励或谓词。
- ⚠️ **两条 spike 段写错的结论，已就地更正。**
  「预先填满缓存即可绕开」不成立：已填满的缓存上 stock 仍会在没见过的变体上崩，全套 33 个失败就是在填满的缓存上发生的。
  「回落到 `naconmax` 会让凸体窄相位完全不跑」也不成立：三种条件下每 chunk 活跃接触数都在 30–45。
  回落方案被否的真实理由是它留着陈旧名字、让 Warp 每次启动继续打印 `named symbol not found`——把响亮的崩溃换成安静的崩溃。
- **判别方法本身是本轮的教训。**
  `qpos` 有限、不抛异常、接触数正常，这三项在被否决的方案下同样成立；接触数在 stock 自己两次运行之间就摆动 29–46。
  把三个候选分开的是仓库自己的门跑成什么样，不是任何单一物理量。
- 证据：`results/gen2sim2real_s1/w7-20260915T040000Z-0c3b985-mj313-switch/`。

## 2026-09-14

### W3 — 策略第一次在实际 gsplat 渲染上闭环，两臂初态配对核验到 bank 层

此前每个外观数字都测在一张没有任何东西依赖它的静帧上，每个策略数字都测在模拟器自己的光栅器上。
这一轮把两者接上：同一个任务、同一个 checkpoint、同一套物理、同一个判据，一个 `--images` 开关决定策略看到的奶油奶酪盒是 LIBERO 的网格还是 A01 的 3DGS 渲染面。

- **开关落在观测构建器里，不在策略预处理之前。**
  合成后的帧走与 native 臂完全相同的 `predict_action_batch` → `resize_image_for_policy` → 动作反归一化路径，因为一个对图像特判的桥可以在真桥失败时照样通过。
  两臂都执行每次观测恰好一次 MJWarp 渲染，只有交出去的东西不同。
- **物体从原生渲染里精确剥离。**
  `cream_cheese_1_main` 的视觉网格是 geom 104（`group=1`、`contype/conaffinity=0/0`），碰撞盒是 geom 105（`group=0`、`1/1`）；把 104 移到 group 7 之后 native 臂启用 `[1, 7]`、gsplat 臂启用 `[1]`。
  不剥离就是把渲染面合成到同一物体的图片上，测不出任何东西。
  `geom_group` 是纯可视化属性，不进入物理。
- **身份是逐帧核验的运行期性质，不是启动期声明。**
  客户端独立从 `package.json` 算出 artifact sha256 与服务握手比对，服务在每一帧的响应里回带该摘要。
  N=20 的 gsplat 臂 11560 次渲染、5780 次逐帧核验中，`distinct_artifact_sha256` 只有一个值 `ba66368dda14…`，`distinct_backends` 只有 `gsplat_cuda`。
- ⚠️ **两臂的配对成立在 bank 层，不成立在 settle 层。**
  `CLAUDE.md` 记着 grep 配置键和读回游标都会通过而运行期仍在重叠，唯一可采信的是对 reset 后的 qpos 做指纹。
  实测：`settle()` **之前**的 bank 初态在两个进程、两张卡之间逐位相同，qvel 恒为 0；`settle()` **之后**不再相同，任意两次运行最大 0.053 L2，而不同 bank 初态之间最小间隔 0.091 L2。
  同一张卡、同一模式的两次运行分歧最大，所以这是 `settle()` 在进程间不可复现，不是两张卡的不对称，也不是扫描错位。
  六组两两比较的最近邻全部落在对角线上，配置解析模式与显式模式逐 episode 取到同一个初态，即声明的协议就是执行的协议。
  可以说「两臂在同一批初态上配对」，不可以说「两臂从逐位相同的初始条件出发」。
- **N=20 把成绩抬过了噪声底。**
  `CLAUDE.md` 记的实测噪声底是每任务 20 局里的 3 到 7 局，上一轮每臂 5 局只能支持「通路可跑通」。
  本轮两臂各 20 局 × 288 控制步，cpu 与 warp 判据都是 20/20，逐 episode 一致。
  天花板既是结果也是这次测量的分辨率上限：支持「换上 3DGS 渲染面没有可测的退化」（Wilson 下界约 0.83），不支持任何更细的比较。
  样本量解决了，区分度没有——`libero_10/t1` 对这个 checkpoint 太容易，要有区分度得换更难的任务或更紧的步数预算。
  配对性由 `check_pairing.py` 直接读产物复核：20 个 episode 的最近邻全部落在对角线上，对角线最大 0.05264、非对角最小 0.07040。
  ⚠️ 该裕度随 N 变窄（N=5 时 1.7 倍，N=20 时 1.34 倍），因为 bank 状态越取越密而 settle 扰动不随 N 缩小；要在更大的 N 上保住这条，得让两臂共用一份 settle 之后的 qpos。
- **归因地板先于归因。**
  同一臂、同一 seed、同一 reset 跑两次，MJWarp 渲染器的输出不逐位相同：agentview 有 195 px 差超过 8/255、均值差 0.063，腕相机 493 px、均值 0.193。
  两臂的实际差异是 958 px / 0.602 与 1895 px / 1.897，高出该地板 4.9 与 3.8 倍（像素数）、9.5 与 9.8 倍（均值），且与物体轮廓像素数之比为 1.53。
- **相机位姿必须用 CPU 双精度重算。**
  MJWarp 的 `d.cam_xmat` 是 float32，腕相机正交残差 2.4e-7，超过 `as_rigid_transform` 的 1e-7 容差。
  闭环改为对 MJWarp 的 qpos 跑 `mj_kinematics` + `mj_camlight`；残差随控制步增长到旋转 6.9e-5、位置 1.95e-4 m，逐帧记在运行 JSON 的 `warp_vs_cpu_pose_residual`。
- **深度语义是测出来的。**
  MJWarp 的深度缓冲是 camera-z 而非射线距离，`buffer = (z − znear) / depth_scale`，在 1.0 处饱和；`znear = 0.001`，闭环取 `DEPTH_SCALE = 4.0`。
- **成本 +13%。**
  N=5、288 控制步、1445 帧观测下 gsplat 臂比 native 臂多 37.7 s；2890 次 gsplat 渲染合计 48.1 s、线上往返 49.5 s，传输开销约 1.4 s。
- ⚠️ **原生基线的通道串是 `warp/warp/cpu`。**
  闭环两臂记的是 `warp/native/cpu` 与 `warp/gsplat/cpu`，三者是三个脚本写的三个串，不要互相代入。
  三个数都不是 CPU-strict 成功率。
- 证据：`results/gen2sim2real_s1/w3-20260914T140000Z-e267c9f-closed-loop/`。

### 合同与文档

- **Commits 一节改为记录本仓库的实际约定。**
  提交由仓库所有者单独署名，不加 `Co-Authored-By`，作者字段不出现 agent。
  此前写的是「遵循 harness 的正常 co-author 约定」，与实际执行相反。
  `CLAUDE.md` 与 `AGENTS.md` 同步。
- **三份 decision.md 按 `CLAUDE.md` 的换行规则重排。**
  `w2e`、`w2f`、`w2g` 原本按宽度硬折行，句子被切断；现在只在结构边界换行，一个句子占一行。
  重排由带不变量检查的脚本完成：去掉全部空白后输入与输出逐字符相同，且没有跨行的 `**` 或反引号。

### W2g — the appearance face finally runs in the scene a policy would be handed

Every appearance number so far came from one asset, alone, on black, one camera
at a time. This runs a Panda, a table and two dual-face assets, with a fixed
main camera and the wrist camera, and composites the 3DGS faces into the scene
by depth for 322 paired frames.

- **The scene is the vendor's, not a sketch.** robosuite's own Panda MJCF and
  `panda_gripper.xml` are attached with `MjSpec`, and the wrist camera is
  robosuite's calibrated `eye_in_hand`. Both asset packages contribute their
  CoACD physics face and their dense-300 3DGS rendering face.
- ⚠️ **robosuite's fragments declare no `<compiler>`, so MuJoCo reads their
  joint ranges as degrees.** They are radians. Every Panda joint limit shrinks
  by 57.3x, joint 1 becomes ±0.0506 rad, and the arm cannot move — which an IK
  solver reports as "unconverged", not as "broken". Fixed by compiling a copy
  that declares `angle="radian"`, with an assertion on joint 1's range.
- **Three things a single-asset render cannot ask, all answered.** With the
  object's own visual mesh switched off in the native pass (otherwise the 3DGS
  is composited over a picture of itself): the robot hides up to 2303 px
  (40.7%) of the mug; the bowl, pushed into place by real contact, hides up to
  1108 px (19.6%) of it; and the rendering face tracks the physics pose to a
  median 3.09 px while the object travels 150 px. The two occluders are
  attributed separately because they are separate code paths — a depth buffer
  and a second gaussian field — and one combined fraction would let either
  break silently.
- **The push is the point.** The grasp was attempted and failed, as W1c's
  10-of-18 predicts; the push does not depend on holding, so contact moves the
  bowl 0.2195 m and the rendering face has to follow. Getting it right took
  three physical corrections, each recorded: pushing at half height toppled the
  mug, a guessed 0.11 m clearance turned the push into a collision, and an
  open-loop push on a 0.02-friction slab coasts ~0.07 m past its target.
- **The recorder ran on the real backend** — 322 captures, `gsplat_cuda`,
  `COMPLETE`, all 322 re-read and verified. ⚠️ It also showed its limit: the P0
  schema carries **one** appearance layer and one manifest digest per camera,
  so a two-asset scene does not fit. This round records the grasp target's
  layer, not the composite; making the composite wear a single asset's digest
  would make that field a lie. Multi-layer records are an open schema change.
- Evidence: `results/gen2sim2real_s1/w2g-20260914T020000Z-ba35294-real-scene/`.
  Videos are in the review folder, not the repo.

## 2026-09-13

### W2f — F06's last edge: the occlusion-order worst-view tier is report-only, verified on a third fresh split

W2e left one sharp edge (A07's order-min threshold at +0.0004) and named a
fix — a floor on the allowed deficit. This round applied it, and a fresh
split said the fix was aimed at the wrong thing.

- **v3, the floor, failed on a new asset.** A 0.05 floor was declared before
  any new view was rendered and a second acceptance split was planned. On it
  **A01's correct face was rejected** by `occlusion_order_agreement_min`
  (−0.0105): its worst-view order across three equally hard disjoint sets is
  0.914 / 0.886 / 0.818, a spread of 0.10, while its mean moves 0.017. The
  floor never touched A01 — twice its deficit was already 0.17. On the same
  tier A07's frozen72 passed two sets and failed the third by 0.0016.
- **Why:** per-view order agreement is a fraction over that view's interior
  edge pixels, and the worst view is the one with the fewest — a few hundred,
  just above `MIN_DEPTH_EDGE_PX` — so it is noise by construction. The gross
  failure it targeted, a flattened interior, is already a FAIL through
  `CANDIDATE_MISSING`. Across every negative on every split, only A01's
  rot_x and A07's frozen72 had ever depended on that tier alone.
- **v4: that tier is report-only (∞ in the threshold file); nothing else
  changes, and the gate module is untouched** (md5 recorded in the freeze).
  A third acceptance split was planned after the rule was written. On it:
  **3/3 positives pass, 18/18 single-axis 2 mm offsets fail, 6/6 diagonal
  2/5 mm offsets fail**, and every verdict is identical across all four
  sets — including the two negative results: A07's frozen72 passes geometry
  on all four (v1 rejected it by an IoU-min shown in w2d to be noise; its
  problem was appearance, not geometry), and A01's 2° rotation about x
  escapes on all four (rotation was never the requirement).
- ⚠️ **Thin where it matters:** the mean tier catches the least-visible
  single-axis 2 mm offsets by 0.002 (A01 +x) and 0.0027 (A07 +y) on the
  clean split. 72/72 caught, but "just enough", not "with room". Below 2 mm
  this gate does not separate.
- `gates_geometry_v4.json` is the freeze in force (supersedes v3 → v2 → v1);
  v3 is kept as evidence of the failed attempt. Evidence:
  `results/gen2sim2real_s1/w2f-20260913T220000Z-00bbb24-f06-holdout/`.

### W2e — F06 closed: the geometry gate judges two tiers, worst view and cross-view mean

The w2d diagnosis said the thresholds were not the problem, the aggregation
was: a 2 mm rigid offset degrades almost every view a little and no view a
lot, and over a wide view distribution the worst view is decided by the
hardest geometry, which a correct face fails about as badly as a displaced
one. This round changes the aggregation and re-freezes.

- **`judge` reads two tiers per metric** (`TIER_KEYS`): the worst view
  (`<metric>_min`/`_max`, the old keys) for "wrong from one direction", and
  the cross-view mean (`<metric>_mean_min`/`_mean_max`, new) for "slightly
  wrong from every direction". Status checks come first and apply to both. A
  threshold file without `_mean_` keys judges exactly as before — pinned.
- **Fitted on a development split, verified once on acceptance.** The mean
  tier takes the v1 midpoint rule between the correct face and the
  (1,1,1)/√3 2 mm offset; the worst tier is a gross-failure check only —
  at most twice as far from perfect as the correct face's own worst
  development view — and is fitted to no negative. Frozen as
  `gates_geometry_v2.json` with input sha256s, all aggregates and every
  verdict; v1 is untouched.
- **Result on acceptance: 0/3 false rejects, 0/18 false accepts at 2 mm**
  (w2d: 3/3 and, after refitting, 8/18). Both tiers do work: 7 of the 18
  offsets are caught only by the mean tier; the other 11 are caught first by
  the worst-view tier of `occlusion_order_agreement`, which drops from ~0.99
  to ~0.85 under 2 mm and is the most offset-sensitive metric of the three —
  w2d had only diagnosed IoU. A04's hole false reject is gone: the hole's
  worst tier is now a gross check and the mean tier carries the 2 mm
  discrimination.
- ⚠️ **Two edges recorded, not hidden.** A07's `order min` threshold, 0.9910,
  is the "twice the deficit" rule collapsing on a near-perfect positive: the
  acceptance margin is **+0.0004**, and frozen72 on A07 is rejected by that
  one threshold alone (its mean IoU is *higher* than the dense fit's), so
  "A07's frozen72 fails geometry" is not established. The fix — an absolute
  floor on the allowed deficit — needs a fresh split and is not applied after
  looking at acceptance. A01's 2° rotation about x escapes by +0.0031;
  rotation was never the requirement.
- Evidence: `results/gen2sim2real_s1/w2e-20260913T200000Z-ee1a159-f06-close/`.

### W0.2–W0.4 — the NPZ colour contract, ROI metrics, and a container predicate

Three more audit findings, all of them judgements that measured the wrong thing
rather than numbers that came out wrong.

- **F02, the colour contract.** `gsplat_npz_v1` stores an array called
  `sh_coefficients` and nothing saying what its numbers mean. `s0_gsplat_alignment`
  fills it with real SH DC coefficients (`(colors - 0.5) / SH_C0`) and reads it
  back through `sh_degree`; `stage1a_gs_r0` fills it with the literal linear RGB
  it trained, because gsplat takes an `[N,3]` colors tensor as direct colour.
  **Both files carry the same schema name**, so a shared consumer silently
  renders one producer's asset wrong. v2 adds a required `color_encoding` field;
  `load_gsplat_npz` is the one loader and **refuses to guess** — a v1 file needs
  an explicit `assume_color_encoding`, and the result records whether the
  encoding was read or assumed. `colors_for_rasterization` returns
  `(colors, sh_degree)` so the branch happens once. Both producers now declare.
- ⚠️ **A coincidence worth recording**: `0.5 + C0·x = x` has a fixed point at
  **x = 0.6964**, so near 0.7 the two decodings almost agree. A draft of the
  test picked 0.7 and measured a difference of 0.0025 — any colour-contract
  check that samples near that brightness concludes, wrongly, that the encoding
  does not matter. Pinned by its own test.
- **F07, the ROI metric.** `evaluate()` averaged absolute error over the whole
  image and published it as `masked_rgb_mae_mean`; the name said masked, the
  computation was not. On the audit's counterexample — a 2×2 object rendered
  entirely wrong in a 16×16 frame — the object's own error is 255 and the
  reported figure was 3.984. Now `roi_rgb_mae_*` over the mask,
  `full_image_rgb_mae_*` under its real name, `outside_silhouette_mae_mean` for
  floaters and bleed, and `mask_area_fraction_mean`, which is exactly the
  dilution factor. `load_images` already returned masks; the call sites had been
  discarding them with `_`.
- **F03, the container predicate.** The ball-into-bowl criterion accepted a scene
  with **no bowl**: a ball on the bare floor sits below any rim and inside any
  footprint. Both of the experiment's own sanity checks passed with the bowl
  removed, because they only discriminated on horizontal radius — the negative
  control had no discriminating power, which is the one thing a control is for.
  New `pipeline/env/physics_acceptance.py`: geometry alone cannot answer "is it
  in the container", contacts can. `contained_and_supported` requires *within
  inner radius*, *top below rim*, *above the inner floor*, *touching the
  container*, and *settled and stayed settled* — and each of the four negatives
  the plan names trips a **different** one, which a test asserts.
  `hull_manifest` rejects an empty or unreadable part list before anything
  simulates; `summarise` turns failures into a non-zero exit code, which the S2
  smoke script did not do.
- ⚠️ **The published 0.433 success rate is inflated by an unknown amount.** The
  bowl was present in the actual run, but the criterion could not separate
  "landed in the bowl" from "bounced out and stopped on the floor within its
  footprint". The flip-rate conclusion survives — both arms shared the predicate,
  so the bias is common-mode — but **the absolute success rate is not citable**.
- ⚠️ Not done: migrating archived v1 artifacts; the same-loader/same-renderer
  black/white/colour GPU check the plan asks for; re-running the 30 episodes
  under the new predicate; wiring the S2 script to `summarise`. F05, F06, F08,
  F10 untouched, and the three assets are still not re-scored under the fixed
  geometry gate.

### W0.1 — the geometry gate now separates "not applicable" from "measurement failed"

An external audit reproduced the gate returning **PASS** for a candidate whose
interior depth had been flattened to nothing. Every claim below was
re-established independently against this tree, not taken from the audit's own
scripts.

- **The defect.** `aggregate()` dropped non-finite values and `judge()` reported
  whatever remained as *vacuous*, so two opposite situations shared one path to
  PASS: the **reference** genuinely lacking a structure, and the **candidate**
  losing a structure the reference has. Reproduced: 348 reference interior edge
  pixels against 0 in the candidate → PASS. Worse, one such view among 31 good
  ones was dropped from the worst-case aggregation, so the reported worst
  `occlusion_order_agreement` was **1.0**.
- **The fix.** Every sub-metric now carries a per-view status — `OK`,
  `NOT_APPLICABLE` (the reference has no such structure), `CANDIDATE_MISSING`
  (the reference has it and the candidate does not → **FAIL**), `ERROR`. The
  overall verdict has five states; `INCOMPLETE` ("applicable but too few views
  measurable") did not exist before. The same counterexamples now all FAIL, and
  `vacuous` retains only the sub-gate whose reference genuinely lacks structure.
- ⚠️ **I reintroduced the same class of bug while fixing it**: the new
  `aggregate()` defaulted a missing status to `OK`, so an all-NaN metric reached
  the threshold comparison and `nan > 6.0` read as a pass. Caught by an existing
  test. Guarded twice — status is now inferred from value finiteness, and a
  non-finite aggregate can never reach a threshold comparison.
- 8 regression tests written from the audit's counterexamples.
- ⚠️ One audit sub-claim did **not** reproduce: an entirely empty candidate
  already FAILed, on `silhouette_iou`, not PASSed.
- ⚠️ **The three assets have not been re-scored under the fixed gate.** Whether
  any of them exhibits this degradation is open.

### Two published numbers corrected in place

- **F04, the flip-rate bound.** "Below 3.3%" was wrong: the 3 repeats of each
  initial state are **not** 3 independent samples. The correct unit is the
  initial state — 30 independent states, zero differing, one-sided exact 95%
  bound **1 − 0.05^(1/30) = 9.50%**. A true flip rate of 8% would still show
  0/30 differing states **8.20%** of the time, so this data cannot rule 8% out.
  Reaching a 1% bound needs **299 independent initial states**.
- **F09, the divergence unit.** `8.4e-2` comes from `max|qpos_a − qpos_b|`, and a
  freejoint's `qpos` mixes xyz in metres with a dimensionless quaternion — it
  **cannot be read as 8.4 cm**. A pure 4.81° rotation gives `max|dqpos| = 0.042`
  with displacement exactly **0.000 m**. Struck through in both decision docs.
- Evidence: `results/gen2sim2real_s1/w0-20260913T040000Z-7c34705-gate-status/`.

## 2026-09-12

### The nondeterminism does not flip outcomes — S4's real constraint is sample size

- **0 outcome flips in 30 episodes × 3 rendered repeats.** Trajectory divergence
  is not automatically a problem: 8.4e-2 m of drift matters only if it crosses a
  decision boundary, and nobody had checked whether it does. On a ball-into-bowl
  task with drop points deliberately straddling the rim, no rendered repeat ever
  disagreed with another, and none disagreed with the unrendered run.
- **The renderer is not a confound**: success rate 0.433 with rendering off
  (n=30) and 0.433 with it on (n=90), z = +0.00. The "render in both arms to
  make the perturbation common-mode" mitigation is **not needed on current
  evidence** — still free insurance, no longer a requirement.
- ⚠️ **0/30 is not 0.** By the rule of three the 95% upper bound is 3/n: **10%**
  per episode, **3.3%** per rendered run. The honest claim is "flip rate below
  3.3% with 95% confidence", not "zero".
- **Rendering runs at CONTROL frequency, not physics frequency** — 0.002 s
  timestep and 10 Hz control is one render per 50 steps, the setting ADR 0003's
  latency work used. Rendering every physics step is a scenario no RL loop runs
  and is 11× slower (43.3 s vs 4.4 s per rollout); its flip rate is untested.
- **Sample size is the real cost, and it has nothing to do with the
  nondeterminism.** At the measured p = 0.43, detecting a difference in success
  rate needs **94 episodes per arm for 20 pp, 389 for 10 pp, 1555 for 5 pp**.
  That follows from the outcome being binary, not from anything MJWarp does.
- **Revises the operational reading of the 2026-09-11 isolation round**, which
  stands at the trajectory level: rendered rollouts still cannot be replayed
  step by step. But "a vision policy and a state policy do not share dynamics"
  did not show up as any difference in outcome or in success rate here.
- ⚠️ One task, passive (no policy, no closed loop), 1.4 s episodes, 10 Hz only,
  `nworld=1`. Whether feedback amplifies or suppresses the perturbation in a
  controlled task is untested.
- Evidence: `results/gen2sim2real_s1/s4-20260912T020000Z-3a7206d-protocol/`.

### Why rendering breaks MJWarp physics — four obvious explanations, all falsified

- **The premise is established: the physics is order-dependent by construction.**
  `mujoco_warp/_src` uses float atomics heavily — `constraint.py` **52**,
  `smooth.py` 38, `solver.py` 19, `island.py` 17. Float atomic addition does not
  commute, so once contacts produce constraint rows the solver's output is a
  function of thread commit order, not of its inputs alone. Without rendering
  the launch pattern repeats exactly, the commit order repeats, and results are
  bitwise stable — which is why "identical with rendering off" is a result and
  not luck.
- **Contacts are necessary.** In a contact-free scene (zero gravity, no floor,
  bodies drifting apart, 0 contacts in 1200 steps) rendering is **bitwise
  harmless**: `render/render` and `off/render` are both identical. The same
  pairs diverge in the contact-rich scene.
- **Not generic GPU concurrency.** A comparably sized warp kernel that never
  touches `Data`, launched every step, changes **nothing** bitwise.
- **Not per-call Warp module creation.** `render()` does build a fresh module
  every call (`@wp.kernel(module="unique")` inside the function body), but a
  do-nothing kernel built the same way every step changes **nothing** bitwise.
- **Not a change in the contact set.** `qpos` first differs at step **223**;
  `nacon` only at step **540**. Same contacts, different arithmetic — the
  contact set diverging is a consequence 317 steps downstream, not the cause.
- ⚠️ **Still unestablished: what inside `render()` perturbs the order.** Since
  concurrency and module creation both fail to reproduce it, the trigger is
  narrower than either. Needs kernel-level profiling or reading the reduction
  code; not done.
- **Adopted disposition for S4.** (1) The exit condition (策略成功率对比实验)
  must be a **statistical** comparison across seeds and episodes, not matched
  trajectories — which serious RL comparison requires anyway; this finding makes
  it mandatory rather than merely good practice. (2) For datasets and open-loop
  evaluation, run physics with rendering **off** (bitwise reproducible), record
  trajectories, and render frames afterwards from recorded states — this does
  **not** work for closed-loop vision policies, which need images during the
  rollout. (3) Whether mujoco_warp offers a deterministic-solver option: not
  checked.
- ⚠️ Consequent limit on any "rendering ON vs OFF" policy comparison: the
  difference necessarily contains this non-reproducibility and cannot be
  attributed wholly to "sees pixels".
- The 2026-09-11 isolation entry's "mechanism undetermined, consistent with
  rounding order changing with kernel scheduling" is **corrected** in place —
  that form is now falsified.
- Evidence: `results/gen2sim2real_s1/s4b-20260911T164500Z-7a461c5-isolation/`
  (addendum).

## 2026-09-11

### S2 exits — the collision smoke test, and CoACD's hulls finally do something

- **S2's exit condition (`流程手册` §8: 冒烟测试全过, 无报错/穿模) is met.** All
  three assets dropped onto a floor with their CoACD hulls as collision
  geometry: settled penetration **0.11–0.22 mm** against a 1 mm tolerance, no
  errors, no NaN, all settled.
- **Why it had been open**: CoACD ran back on 2026-09-11 (A01 1 part, A04 3,
  A07 4), but no MJCF anywhere referenced a part and the appearance provenance
  mentions `coacd`/`collision` **zero** times. The decomposition had never been
  assembled into a simulable model, so it had never been shown to *do*
  anything.
- **The discriminating control**: MuJoCo silently treats a single `type="mesh"`
  collision geom as its **convex hull**, filling a mug or bowl solid — exactly
  what CoACD exists to prevent and exactly what "did it run" cannot see. A probe
  is placed at a void point (inside the convex hull, outside the mesh, maximum
  clearance), which needs no drop and no guess about opening orientation.
  **A07: 0.000 penetration with the decomposition, -10.8 mm with one hull.
  A04: 12.6× apart.** First evidence that the CoACD outputs change simulation
  behaviour.
- ⚠️ **Two judgement fixes, both mine, both of which produced confident wrong
  verdicts first.** (1) Taking the minimum penetration over a whole drop reads
  the *impact transient*, where a soft-contact solver is supposed to
  interpenetrate; that scored 10–19 mm and failed all three. 穿模 is
  *persistent* interpenetration, so the gated value is the settled tail — same
  data, 0.11–0.22 mm. (2) A01 was failed by a void-volume threshold I invented;
  the real reason it cannot be judged is that **CoACD returned 1 part**, so the
  decomposition and the single-hull negative are the same model and no control
  can discriminate. Now VACUOUS by part count, which is a fact rather than a
  threshold.
- ⚠️ **CoACD outputs are still not wired into the appearance provenance** (still
  0 references). The S2→S3 interface contract (MJCF + visual high-poly +
  collision convex decomposition) is half done.
- ⚠️ The smoke-test MJCFs are generated inline by the script, not reusable asset
  MJCFs in the repo. Single-object drops and a void probe only — no
  object-to-object contact, no grasp, no `solref`/`solimp` sensitivity check.
- `pipeline/appearance/README.md`'s status table had stopped at 2026-09-10 and
  was missing five rounds; it now carries A07, S2, S3 and the three S4/4b
  entries, and its `P1/S3 INCOMPLETE` warning is corrected to say what actually
  moved (real-object GS and quality QA exist; **the training loop still does
  not**, and the shipped rendering faces fail the geometry gate).
- Evidence: `results/gen2sim2real_s1/s2-20260911T190000Z-057aced-collision-smoke/`.

### ADR 0003's last open item — the geometry gate, designed and frozen

- **`appearance_geometry_gate`** — new. Every threshold in `gates.json` compares
  a *mesh* render against another *mesh* render and is therefore calibrated at
  IoU exactly 1.0 and edge chamfer exactly 0.0 px. None of them asks whether the
  thing the policy **sees** sits where the thing the policy **touches** is. This
  does, and needs its own thresholds: a soft volumetric representation never
  reaches the R0 population's numbers, so reusing them would reject every 3DGS
  ever trained.
- **Requirement met: a 2 mm rigid offset of the rendering face is rejected on
  all three assets**, with no positive control rejected. Detection floors —
  translation 1 mm / 0.5 mm / 2 mm, scale 1% / 1% / 0.5% (A04 / A01 / A07).
- **The three shipped 72-view rendering faces all FAIL the new gate.** The
  thresholds were derived from the 2 mm requirement, and the shipped artifacts
  miss by far more than the 2 mm negative does (A04 IoU 0.709 against a 0.9005
  threshold, where the 2 mm negative scores 0.8928). Independent second reason —
  after the S3 round's — to make the 300-view fit the new baseline.
- **Only two of three sub-gates survived calibration.** G1 (outer silhouette)
  and G3 (through-hole transparency, occlusion ordering) gate. **G2 (depth-edge)
  is report-only**: the directed form is maximised by noise, so the *worse*
  frozen-72 artifact beats the dense one on all three assets (A04 10.0 vs 49.4);
  the symmetric form's cross-view mean orders them correctly (12.05 vs 16.89)
  but moves only ~8% at 2 mm. Same disposition, and the same reasoning, as
  `stage1b_texturing`'s "report, don't gate" on MAE and histogram intersection.
- **Four ways the first draft measured the wrong thing, all of which produced
  plausible numbers**, each now pinned by a test: `mask ^ erosion(mask)` counts
  every through-hole's inner rim as "silhouette", so the mug handle drove the
  contour metric and G1 shared a failure mode with G3; p95 of alpha over a whole
  hole reports the blur rim, not a filled hole (A04's positive read 0.9275, and
  0.4513 once the rim is eroded); a near-empty edge set promoted by worst-case
  aggregation produced 414 px on one A01 view; and the directed metric that
  fixed the third introduced the noise reward above.
- ⚠️ **Even the positive controls sit at 11–18 px contour chamfer and IoU
  0.87–0.95.** That is this GS recipe's fringe — 150k points, degree-0 SH, no
  adaptive density control, and **no alpha or mask supervision at all**. The
  frozen thresholds encode that fringe, so a recipe change requires
  recalibration or the gate silently loosens.
- ⚠️ **A07 rotation is undetectable at every magnitude tested**, because the
  bowl is near-symmetric about Z — an asset property, not a gate weakness, and
  the same conclusion the A07 round reached about its own negatives. Rotation
  coverage rests on A01 and A04 at the suite level.
- ⚠️ Not wired into `stage1a_gs_r0`; it is a module plus a calibration script,
  on no pipeline path yet.
- ⚠️ A01's `occlusion_order_agreement` is non-monotone across the sweep
  (0.5430 at 0.5 mm, 0.5942 at 2 mm); suspected to follow from the box being
  nearly convex with few interior depth edges, **not established**.
- Evidence: `results/gen2sim2real_s1/s4b-20260911T180000Z-1cea301-geomgate/`.

### ADR 0003's fourth unknown established — and the answer is no

- **Calling `render()` inside the step loop makes MJWarp physics
  non-reproducible.** Not a fixed offset: two rollouts that both render, from
  the identical initial state, diverge from *each other* — first differing step
  216, reaching **8.4e-2** by 1.6 s. Meanwhile two rollouts that never render
  are **bitwise identical**.
- **The culprit is `render()`, which is the opposite of the prior.** Building a
  render context and never calling it: bitwise identical. Calling `refit_bvh`
  every step without `render` — the call that actually *writes* BVH state —
  **also bitwise identical**. Only adding `render` diverges.
- Sensitivity control: a `qpos[0] += 1e-9` nudge amplifies to 9.19e-2 over the
  same horizon, so "bitwise identical with rendering off" is a real result and
  not an insensitive comparison.
- Scene: floor plane plus four free bodies (A07 bowl mesh, A04 mug mesh, sphere,
  box) dropped from 0.25–0.78 m; first contact at step 113, peak 13 contacts,
  `max |qpos(final) - qpos(0)| = 1.83`.
- **Consequences.** A vision policy and a state policy do not share dynamics, so
  any A/B between them conflates "sees pixels" with "lives on a different
  trajectory". Rendered rollouts cannot be replayed for debugging. `refit_bvh`
  may stay in the physics loop as long as `render` does not.
- ⚠️ **The earlier BLOCKED status was wrong.** `s4b-20260910T085000Z` recorded
  `mujoco_warp` as absent from all four conda envs; that came from a shell
  quoting failure. `openvla-oft` has carried 3.10.0.2 throughout — it is the env
  the 9.15× MJWarp speed-up was measured in. No reinstall was needed and the
  CLAUDE.md constraint on MuJoCo versions was never touched.
- ⚠️ `render()` vs `get_rgb()` could **not** be separated: an intermediate run
  testing `render` without `get_rgb` also diverged, but since rendered runs are
  not reproducible against themselves, that difference sits inside the spread.
- ⚠️ Mechanism unestablished (no source reading, no kernel profiling); `nworld=1`
  only; one scene, one MJWarp version; CPU MuJoCo untested.
- Evidence: `results/gen2sim2real_s1/s4b-20260911T164500Z-7a461c5-isolation/`.

### S3 closed out — dense view set, SSIM, floater check, `.splat` export

- **The densification result is conditional, and the condition is the point.**
  Swapping the frozen 72-view training set for a 300-view one at **equal
  compute** buys only +0.30 / +1.05 / +1.07 dB (A04 / A01 / A07) — and the
  *worst* test view gets **worse** on all three (A04 30.92 → 30.00 dB). Equalise
  visits per view instead (2000 → 8333 iters, same 27.8 visits) and it is
  +2.73 / +3.98 / +4.04 dB with SSIM +0.019 / +0.026 / +0.036 and the worst view
  up too. More views only pay if you pay for them.
- **Floaters are fixed by view coverage, not by iterations.** A01's floater rate
  — lit pixels outside the true silhouette — is **12.01%** on the frozen set,
  **12.04%** on 300 views at equal compute, and **1.93%** once visits are
  equalised. The defect is nearly invisible in PSNR; without a separate floater
  metric S3's largest flaw averages away.
- Dense sets close two specific gaps in the frozen set: polar 25.1–104.9°
  (the frozen train split **never goes below the equator**) and radius
  0.8–1.25× base (the frozen set is a **single shell**). `camera_index` from
  1000 keeps them disjoint from the frozen 0–115.
- Ground truth for the 900 dense views is **CPU**-rendered (7.7–10.0 s per
  asset). MJWarp's measured 10.20/255 disagreement with CPU would otherwise be
  trained into the fit and then scored against CPU-rendered test views.
- **`appearance_gsplat_ply`** — new. `gsplat_npz_v1` stores *activated* values
  and refuses to guess producer conventions; INRIA PLY stores *unactivated*
  ones. This module is where that bridge is declared and pinned by tests.
- **The colour convention is a required argument, not a default.**
  `stage1a_gs_r0` hands `rasterization` an `[N,3]` colors tensor, which gsplat
  treats as **literal RGB, never evaluating an SH basis**; those values then sit
  in the npz's degree-0 SH slot because that is the only slot the format has. A
  viewer decoding them as `f_dc` renders the object washed out. Round-trip
  render agreement is **1e-07 / 255**; the negative control (colour convention
  wrong) is **10.1–22.0 / 255**, eight orders of magnitude apart.
- `test_appearance_gsplat_ply.py`, 10 tests, checks file bytes against the INRIA
  formula rather than against our own reader — a self-consistent writer/reader
  pair agrees with itself whatever convention it invented.
- `stage1a_gs_r0` now writes `gs_r0.splat.ply` beside `gs_r0.npz` and reports
  `interchange_ply`. **The npz remains the artifact of record.**
- ⚠️ **The 300-view set is not the new baseline.** The frozen 72-view split and
  its recorded numbers stand; this round only priced densification.
- ⚠️ **Floater rate is reported, not gated.** A01's 12.01% is fully compliant
  under the current gate set, which is itself the finding; a threshold needs a
  distribution across more than 3 assets.
- ⚠️ The `.splat.ply` has never been opened in a third-party viewer — validation
  stops at "decodes by the INRIA formula and re-renders identically".
- Evidence: `results/gen2sim2real_s1/s3-20260911T162718Z-7a461c5-dense/`.

### A06 retired, A07 admitted, three assets through CoACD, MJWarp characterised

Retroactive entry: commit `7a461c5` landed this work and its `decision.md` but
never recorded it here.

- **A06 retired.** Alone among the three pilots it had never been through the
  repo's CoACD pipeline (0 files in `results/coacd_*` mention it, vs 411 for
  A04 and 24 for A01) and has no source texture. Its code path is **kept**, so
  frozen Stage1 A stays reproducible; retirement is expressed by
  `ACTIVE_IDS = ("A01", "A04", "A07")`.
- **A07 `akita_black_bowl` admitted** — real scanned texture, CoACD-proven
  (20 hulls, Hausdorff 5.59 mm), and **concave**, an axis neither the box (A01)
  nor the mug (A04) covers.
- **A latent pipeline bug the new asset exposed.** Conditioning rendering
  assumed every asset's base body sits at the world origin. A07's
  `base_body_pos` is `[0, -0.1, 0]`; A01/A04/A06 all happen to be zero. The R0
  positive control failed outright (IoU **0.093**, edge p95 **207 px**) *and the
  negative controls returned nearly identical numbers* (jitter negative 0.0928
  vs positive 0.0927) — the whole control suite had no discriminating power.
  Fixed by `make_condition_xml(base_body_name=...)` zeroing that body's pose;
  controls then PASS at IoU 1.0 / edge 0.0.
- **MJWarp: 9.15× end-to-end (25.2× pure render) via camera-level batching** —
  so "MJWarp only parallelises worlds" is falsified. **But its pixels cannot
  replace the CPU reference**: masked MAE 10.20/255 mean, 13.45 max, which is
  3.3× A01's entire 3.058 MAE gate and level with A04's 13.553. Usable as an
  accelerator only where both sides are MJWarp.
- ⚠️ `gates.json` was overwritten in the working dir during the A07 run and
  restored from the repo archive; `--gates-out` now gives new assets their own
  frozen file and `import_report.json` merges rather than overwrites.
- Evidence: `results/gen2sim2real_s1/stage1a-20260911T103000Z-8cbc6af-A07/`.

## 2026-09-10

### S4 / 4b — two of ADR 0003's four unknowns established

- **Held-out view quality**, test split (32 frozen, never-trained views), PSNR
  and SSIM: A04 34.41 dB / 0.9654, A01 34.96 dB / 0.9530, **A06 24.93 dB /
  0.8722** — A06's synthetic high-frequency checker is beyond a 150k-point,
  degree-0-SH GS with no adaptive density control.
- **Latency / VRAM** (A04, 149,976 gaussians; main+wrist = 2 poses per world,
  one batched rasterisation of 2N cameras): at 256², N=32 → 19.75 ms/call,
  1397 MiB peak, 3240 cameras/s. At 10 Hz control that is ~20% of a step.
- **Counter-intuitive and reproducible: 256² is slower than 512² at N=1**
  (3.67 vs 1.80 ms), crossing over near N=8 and only winning at N=32. Two
  independent runs agree; a 30-iteration global warm-up did not change it. Tile
  binning is the suspected mechanism, **unverified**.
- ⚠️ Single-object numbers are a floor, not a scene estimate — a LIBERO scene
  carries far more gaussians.
- ⚠️ `ensure_gsplat_cuda` reports `matches_s0_recorded_build: false`, so these
  are smoke-level until the appearance env rebuilds gsplat from source.
- ~~Blocked: renderer ON/OFF physics isolation, `mujoco_warp` installed in none
  of the four conda envs.~~ **Retracted 2026-09-11** — the probe behind that
  claim had been mangled by shell quoting; `openvla-oft` has carried
  mujoco_warp 3.10.0.2 throughout. See this file's 2026-09-11 entry for the
  finding that unblocking it produced.
- ~~Still to design: the silhouette / depth-edge / occlusion gate.~~ **Designed and frozen 2026-09-11**; see this file's entry for that date.
- Evidence: `results/gen2sim2real_s1/s4b-20260910T085000Z-9c86acf-adr-facts/`.

### Stage1 orbit video

- `stage1_orbit.mp4`: 240-frame 360° orbit with the polar angle easing across
  the frozen rings' 35–85° band, 2×2 panels (A04/A01 × original/variant), built
  from the same `look_at_c2w` the frozen camera manifests use. A04's two panels
  are near-indistinguishable; A01's scrambled logo is obvious in motion.

### Framing correction — MAE and histogram were never Stage1 B gates

- `stage1b_texturing.py` gates only `silhouette_iou_min` and
  `edge_p95_px_max_at_512`; the comment above that block states MAE and
  histogram intersection are "calibrated for EXACT round-trip recovery (R0),
  not generative identity-recovery -- report, don't gate". Earlier entries that
  read A04 as passing an MAE gate and failing a histogram gate described a gate
  set that does not exist. **All four evaluated R1 runs pass the actual gates**
  (IoU 1.0000, edge p95 0.00).

### A06 R1 repaired and evaluable

- **Depth restored.** `manifests.sha256` records 116 `A06/proctruth/depth/`
  entries; the files were missing from the working run dir while rgb/mask and
  the condition's `model.xml` survived. Re-rendering that XML (mesh sha256
  matched against `provenance.source_files_sha256.source_obj`, paths remapped
  `/home/sparkle1128/` → `/root/`) reproduces the surviving RGB at MAE
  0.27–0.36 / 255 with mask IoU 1.0000 — 6× under the asset's own 2.0 gate.
- **Conditioning corrected.** The previous unlit set was rendered with
  `texture_path=None`, i.e. flat material grey; A06's albedo is the procedural
  two-colour checker. Re-rendered from the checker, the unlit conditioning
  reproduces the albedo at 0.977–0.988.
- **Material aligned with the R0 control** for all three assets.
  Measured: `texuniform` and `reflectance` are no-ops here — MuJoCo honours
  `texuniform` only for `type="cube"` textures and `reflectance` only for
  planes/boxes, and swapping them left MAE 8.95 / hist 0.7929 / gain 1.1015
  identical to four decimals. `shininess` is not a no-op, which A06 needs.
  This also falsified the competing hypothesis that A01's scrambled logo came
  from `texuniform` bypassing the mesh UVs (variant.obj carries 9454 vt).
- **Finding: A06 is not a valid identity-recovery subject.** Gates pass, but
  MAE 63.71 / hist 0.0813, and the model ignores the checker and paints a plain
  grey toaster. Its "identity" is synthetic tool truth, not a real appearance,
  and its 2.0 MAE threshold was calibrated from a 9.27e-05 round-trip.

### A04 overshoot characterised — upstream, reproducible, not ours

- Seed-stable: render gain 1.1015 (seed 17) vs 1.1050 (seed 42), 0.3% apart.
  **After gain-matching the reconstruction is near-perfect**: MAE 3.06 / 3.03,
  std 28.72 / 28.62 against orig 28.32.
- Texture percentiles show the mechanism: original p50 227, generated p50 254,
  p95 255 — the model paints the near-white mug pure white (0.996 vs the true
  0.884; ratio 1.127 ≈ the measured render gain).
- Clipping happens inside TRELLIS.2, `trellis2_texturing.py:336`
  (`np.clip(attrs * 255, 0, 255).astype(np.uint8)` in `postprocess_mesh`), so
  the float values are gone before our extraction sees them. The earlier
  "clipping ruled out" note applied to the render (0.000% saturated), not the
  texture; corrected.
- Evidence: `results/gen2sim2real_s1/stage1b-20260910T074649Z-3209484-a06fix/`.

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
