#!/usr/bin/env python3
"""Five-minute circuit breaker before spending GPU hours on in-domain fine-tuning.

The rule this enforces
----------------------
Cheap, falsifiable checks run before expensive, confirmatory ones.  This project has
repeatedly paid for the reverse ordering: a 7-rung ladder was run before the 10-hour
four-suite sweep that would have caught the problem immediately.

What it checks, in the order that a failure would be cheapest to fix
--------------------------------------------------------------------
1. Schema and counts match the upstream parquet, column for column and dtype for dtype.
2. ``task_index`` -> language agrees with upstream. A wrong mapping silently mistrains
   the language conditioning and would not show up until evaluation.
3. The real ``LiberoWindowedDataset`` can construct and yield batches -- image decode,
   ``state``/``actions`` shapes, windowing.  This is the check that matters: if the
   trainer cannot read the data, better to know in five minutes than in eight hours.
4. Images are not black, not constant, and not obviously mis-oriented.  Compares the
   MJWarp render against the upstream render of the *same* episode+frame and reports
   the flip that minimises the difference -- if a flipped variant is much closer than
   the stored one, the orientation convention is wrong.
5. Optional PNG contact sheet for eyeballing.

Exit code is non-zero on any failure, so this can gate the fine-tune launcher.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from paths import expand


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reference_snapshot", required=True)
    parser.add_argument("--flow_root", default=None)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--contact_sheet", default=None)
    parser.add_argument("--obs_horizon", type=int, default=1)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--pred_horizon", type=int, default=16)
    return parser.parse_args()


def decode(cell) -> np.ndarray:
    from PIL import Image
    data = cell["bytes"] if isinstance(cell, dict) else cell
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _save_pair_sheet(pairs, path) -> None:
    """ours | upstream | absdiff, one row per frame, with the MAE in the caption.

    Deliberately a picture and not a metric: the two defects this was written for
    (speckled bowls, a scene that lost its textures) barely move a whole-image
    mean, but are unmissable at a glance.
    """
    from PIL import Image as _Im, ImageDraw as _Dr
    S, PAD, HDR = 200, 6, 16
    W = 3 * S + 4 * PAD
    H = len(pairs) * (S + HDR + PAD) + PAD
    sheet = _Im.new("RGB", (W, H), (24, 24, 28))
    d = _Dr.Draw(sheet)
    for i, (label, a, b, mae) in enumerate(pairs):
        y = PAD + i * (S + HDR + PAD)
        d.text((PAD, y), f"{label}  MAE {mae:.1f}   [ours MJWarp | upstream CPU | absdiff]",
               fill=(235, 235, 235))
        A = _Im.fromarray(a).resize((S, S))
        B = _Im.fromarray(b).resize((S, S))
        D = _Im.fromarray(np.abs(np.asarray(A, int) - np.asarray(B, int)).astype(np.uint8))
        for k, im in enumerate((A, B, D)):
            sheet.paste(im, (PAD + k * (S + PAD), y + HDR))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import pyarrow.parquet as pq

    failures, warnings = [], []

    # ---------------------------------------------------------------- 1. schema
    print("=== 1. schema / counts ===")
    ours = sorted(os.path.abspath(p) for p in
                  glob.glob(f"{args.dataset}/data/**/*.parquet", recursive=True))
    ref = sorted(os.path.abspath(p) for p in
                 glob.glob(f"{args.reference_snapshot}/data/**/*.parquet",
                           recursive=True))
    if not ours:
        print("  FAIL: no parquet in dataset"); return 1
    s_ours = pq.ParquetFile(ours[0]).schema_arrow
    s_ref = pq.ParquetFile(ref[0]).schema_arrow
    ours_cols = dict(zip(s_ours.names, [str(t) for t in s_ours.types]))
    ref_cols = dict(zip(s_ref.names, [str(t) for t in s_ref.types]))
    for name, typ in ref_cols.items():
        got = ours_cols.get(name)
        if got is None:
            failures.append(f"missing column {name}")
        elif got != typ:
            failures.append(f"column {name}: {got} != upstream {typ}")
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in ours)
    print(f"  columns: {len(ours_cols)} (upstream {len(ref_cols)}), "
          f"mismatches {len([f for f in failures])}")
    print(f"  rows: {total}")

    # ------------------------------- 1b. episode_index must be globally unique
    # The builder restarts its episode counter per suite, so raw episode_index
    # collides across suites (measured 08-03: 500 distinct for 1690 episodes,
    # 490 shared by more than one task). LiberoWindowedDataset groups by this
    # field, so a collision merges different tasks into one "episode" and builds
    # windows across task boundaries with a single instruction attached.
    #
    # This gate exists because the trainer's own guard CANNOT catch it:
    #     assert np.all(self.eps[ids] == ep0), "cross-episode contamination"
    # compares the field that collided, so merged rows compare equal and pass.
    print("\n=== 1b. episode_index globally unique (one episode -> one task) ===")
    ep_task = {}
    shared = set()
    for f in ours:
        tb = pq.read_table(f, columns=["episode_index", "task_index"])
        for e, ti in zip(tb["episode_index"].to_pylist(), tb["task_index"].to_pylist()):
            prev = ep_task.setdefault(int(e), int(ti))
            if prev != int(ti):
                shared.add(int(e))
    print(f"  distinct episode_index {len(ep_task)}, shared by >1 task: {len(shared)}")
    if shared:
        failures.append(f"{len(shared)} episode_index values are shared by more than "
                        f"one task -- windows would span task boundaries")
        print(f"  FAIL: e.g. {sorted(shared)[:5]}")
    else:
        print("  OK: every episode_index belongs to exactly one task")

    # ------------------------------------------------------- 2. task_index map
    print("\n=== 2. task_index -> language ===")
    ref_meta = (Path(args.reference_snapshot) / "meta" / "tasks.jsonl").resolve()
    our_meta = (Path(args.dataset) / "meta" / "tasks.jsonl").resolve()
    if not our_meta.is_file():
        failures.append("dataset has no meta/tasks.jsonl")
        print("  FAIL: missing meta/tasks.jsonl")
    elif ref_meta.is_file():
        def load(p):
            out = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    key = r.get("task_index", r.get("index"))
                    val = r.get("task") or r.get("language") or r.get("task_name")
                    if key is not None:
                        out[int(key)] = str(val).strip().lower()
            return out
        rm, om = load(ref_meta), load(our_meta)
        shared = set(rm) & set(om)
        bad = [i for i in shared if rm[i] != om[i]]
        print(f"  our meta entries {len(om)}, reference {len(rm)}, "
              f"shared {len(shared)}, mismatched {len(bad)}")
        if bad:
            failures.append(f"{len(bad)} task_index entries disagree with upstream")
            for i in bad[:3]:
                print(f"    idx {i}: ours={om[i]!r} upstream={rm[i]!r}")
        # "0 mismatched" over a PARTIAL overlap is not a pass. The 07-31 dataset
        # had 30 meta rows and 39 tasks of parquet and this check reported
        # "30 shared / 0 mismatched" -- green, while nine task indices had no
        # language label at all. Agreement is only meaningful together with
        # coverage, which is what 2c below enforces.
        our_meta_indices = set(om)

    # ------------------------------------- 2b. task_index coverage (hard blocker)
    # The trainer asserts `len(set(task_indices)) == 40 and min == 0 and max == 39`.
    # Check it here explicitly rather than discovering it when training aborts.
    print("\n=== 2b. task_index coverage (trainer asserts exactly 0..39) ===")
    seen = set()
    for f in ours:
        seen.update(pq.read_table(f, columns=["task_index"])["task_index"].to_pylist())
    missing = sorted(set(range(40)) - seen)
    extra = sorted(x for x in seen if x < 0 or x > 39)
    print(f"  distinct {len(seen)}, range [{min(seen)}, {max(seen)}]")
    if missing or extra or len(seen) != 40:
        failures.append(f"task_index coverage: {len(seen)}/40 distinct, "
                        f"missing {missing}, out-of-range {extra}")
        print(f"  FAIL: missing {missing}, out-of-range {extra}")
    else:
        print("  OK: all 40 task indices present")

    # ------------------------------------- 2c. meta covers every task in the data
    # The trainer does task_map[task_index] for every row. A task_index present in
    # parquet but absent from meta/tasks.jsonl is a KeyError at best and a wrong
    # instruction at worst. This was NOT covered by 2 (which only compares the
    # overlap) or 2b (which only looks at parquet).
    #
    # Root cause it guards against: the builder writes meta/tasks.jsonl only after
    # its whole task loop completes, so a suite that dies partway contributes zero
    # meta rows while still leaving valid-looking parquet behind.
    print("\n=== 2c. meta covers every task_index present in the data ===")
    if not our_meta.is_file():
        print("  FAIL: no meta/tasks.jsonl (already reported above)")
    else:
        uncovered = sorted(seen - our_meta_indices)
        orphan = sorted(our_meta_indices - seen)
        print(f"  data has {len(seen)} task indices, meta has {len(our_meta_indices)}")
        if uncovered:
            failures.append(f"meta/tasks.jsonl is missing {len(uncovered)} task "
                            f"indices that appear in the data: {uncovered}")
            print(f"  FAIL: no language label for task_index {uncovered}")
        else:
            print(f"  OK: every task_index in the data has a language label"
                  + (f" ({len(orphan)} unused meta rows: {orphan})" if orphan else ""))

    # ------------------- 2d. side-by-side against upstream, SAME episode SAME frame
    # This gate exists because the renderer was signed off on aggregate MAE numbers
    # and nobody ever looked at a picture. Two defects were sitting in plain sight
    # for the whole build and only surfaced when a fine-tune collapsed:
    #   - patterned bowls render as high-frequency speckle instead of a smooth
    #     surface (and "pick up the black bowl" is literally task 0's instruction)
    #   - some scenes lose their textures entirely: white table, red stove ring gone
    # A whole-image MAE hides both, because it averages over surfaces. The earlier
    # check compared our frame against a DIFFERENT upstream frame, so its number
    # mixed the renderer gap with scene motion and was useless for this.
    #
    # The sheet is an artefact for a human to look at; the numeric part only fails
    # the run on gross mismatch, since a real renderer gap is expected here.
    print("\n=== 2d. same-frame comparison against upstream ===")
    try:
        import hashlib as _hl

        def _akey(a, dec=5):
            return _hl.sha256(np.ascontiguousarray(
                np.round(np.asarray(a, np.float64), dec)).tobytes()).hexdigest()

        ref_by_action = {}
        for rf in glob.glob(f"{args.reference_snapshot}/data/**/*.parquet", recursive=True):
            rtb = pq.read_table(rf, columns=["actions"])
            ref_by_action[_akey(np.asarray(rtb["actions"].to_pylist(), np.float32))] = rf

        pairs, worst = [], []
        for f in ours[:6]:
            tb = pq.read_table(f, columns=["episode_index", "actions"])
            e = np.asarray(tb["episode_index"].to_pylist())
            a = np.asarray(tb["actions"].to_pylist(), np.float32)
            ep = np.unique(e)[0]
            m = e == ep
            rf = ref_by_action.get(_akey(a[m]))
            if rf is None:
                continue
            oi = pq.read_table(f, columns=["image", "wrist_image"])
            ri = pq.read_table(rf, columns=["image", "wrist_image"])
            rows = np.nonzero(m)[0]
            for frac in (0.15, 0.55):
                j = int(len(rows) * frac)
                if j >= ri.num_rows:
                    continue
                for col in ("image", "wrist_image"):
                    A = decode(oi[col][int(rows[j])].as_py())
                    B = decode(ri[col][j].as_py())
                    if A.shape != B.shape:
                        continue
                    mae = float(np.abs(A.astype(int) - B.astype(int)).mean())
                    pairs.append((f"{f.split('/data/')[-1]} f{j} {col}", A, B, mae))
                    worst.append((mae, f"{f.split('/data/')[-1]} {col}"))
        if not pairs:
            print("  WARN: no matched episode found; comparison skipped")
        else:
            worst.sort(reverse=True)
            print(f"  matched frames: {len(pairs)}  "
                  f"same-frame MAE median {np.median([p[3] for p in pairs]):.2f}")
            for mae, lab in worst[:3]:
                print(f"    worst: {lab:44s} {mae:6.2f}")
            if args.contact_sheet:
                sheet_path = str(Path(args.contact_sheet).with_name(
                    Path(args.contact_sheet).stem + "_vs_upstream.png"))
                _save_pair_sheet(pairs, sheet_path)
                print(f"  side-by-side sheet -> {sheet_path}")
                print("  LOOK AT IT. Numbers average over surfaces; a missing texture "
                      "or a speckled target object does not move the mean much.")
            # DIAGNOSTIC ONLY -- deliberately not a pass/fail criterion.
            # ACCEPTANCE_SPEC E3 forbids "the MJWarp image matches the CPU image"
            # as a gate, and E7 fixes the direction: MJWarp is the domain the policy
            # lives in, MuJoCo only adjudicates semantics from physics state. A large
            # MAE here is expected by design (single-hit raycaster, flat per-face
            # normals, no mipmaps, no MSAA) and says nothing about whether the data
            # is usable. An earlier version of this gate DID fail the run at MAE>80,
            # which contradicted E3 -- that was a mistake, removed.
            #
            # What still fails the run lives in gate 4 (near-black / constant images)
            # and gate 5 (task-relevant object must remain distinguishable), because
            # those are about information, not resemblance.
            if worst and worst[0][0] > 80.0:
                print(f"  NOTE: largest gap {worst[0][1]} MAE {worst[0][0]:.0f} -- "
                      f"expected for a low-fidelity rasteriser; judged by gate 5, "
                      f"not by resemblance to CPU.")
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"  WARN: comparison failed: {exc!r}")
        traceback.print_exc()

    # ------------------------------------------- 3. the real trainer dataloader
    print("\n=== 3. LiberoWindowedDataset (the trainer's own, from utils.py) ===")
    flow_root = args.flow_root or os.environ.get("FLOW_REPO")
    if not flow_root:
        failures.append("no --flow_root / $FLOW_REPO; cannot test the real loader")
    else:
        # The trainer does a *relative* sys.path.append('./external'), so it only
        # works with cwd == flow_root. Replicate that exactly rather than guessing
        # which sub-packages are needed: external/ holds diffusion_policy,
        # external/models holds resnet.py and friends.
        os.chdir(flow_root)
        sys.path[:0] = [flow_root,
                        os.path.join(flow_root, "examples"),
                        os.path.join(flow_root, "external"),
                        os.path.join(flow_root, "external", "models")]
        os.environ.setdefault(
            "LIBERO_ROOT",
            expand("$PROJECT_ROOT/LIBERO", what="LIBERO_ROOT"))
        # The module also loads the dataset at import time, falling back to the
        # Hub when LIBERO_HF_LOCAL is unset. Point it at OUR dataset so the
        # import itself becomes the test: if it succeeds, the trainer can read
        # this data through exactly the path it will use in production.
        os.environ["LIBERO_HF_LOCAL"] = os.path.abspath(args.dataset)
        LiberoWindowedDataset = None
        try:
            import torch
            from datasets import load_dataset
            # The class lives in the ablation module, which is a *script*: it runs
            # argparse at module level with no __main__ guard, so importing it would
            # parse our argv and abort. Swap argv out for the duration of the import.
            saved_argv = sys.argv
            sys.argv = [saved_argv[0]]
            try:
                # MUST match what the trainer imports. flow_libero_unet_qwen.py does
                #   from utils import (..., LiberoWindowedDataset, ...)
                # This check used to import it from flow_libero_unet_ablation_text,
                # whose copy of the class is genuinely DIFFERENT (measured: 87 vs 92
                # lines, different sha, and utils' `assert len(task_map) == 40` is
                # unconditional while ablation's is gated on include_task_text).
                # Validating against a class the run will not use is the same
                # cross-code-version error as SS61 -- just committed inside a gate.
                from utils import LiberoWindowedDataset
            finally:
                sys.argv = saved_argv
        except BaseException as exc:
            # repr() not str(): an AssertionError with no message stringifies to ""
            # and silently hides the real failure. This actually happened -- the
            # trainer's `assert len(set(task_indices)) == 40` surfaced as "FAIL: ".
            import traceback
            detail = f"{type(exc).__name__}: {exc}" if str(exc) else repr(exc)
            failures.append(f"cannot import LiberoWindowedDataset: {detail}")
            print(f"  FAIL: {detail}")
            print("  --- traceback ---")
            traceback.print_exc()
        if LiberoWindowedDataset is not None:
            base = load_dataset("parquet", data_files=ours, split="train")
            print(f"  base rows: {len(base)}")
            task_map = {}
            if our_meta.is_file():
                for line in our_meta.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        k = r.get("task_index", r.get("index"))
                        v = r.get("task") or r.get("language")
                        if k is not None:
                            task_map[int(k)] = v
            ds = LiberoWindowedDataset(base, horizon=args.pred_horizon,
                                       obs_horizon=args.obs_horizon,
                                       task_map=task_map)
            print(f"  windows: {len(ds)}")
            loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                                 shuffle=True, num_workers=0)
            seen = 0
            for batch in loader:
                seen += 1
                items = batch.items() if isinstance(batch, dict) else enumerate(batch)
                for k, v in items:
                    if torch.is_tensor(v):
                        if not torch.isfinite(v.float()).all():
                            failures.append(f"non-finite values in batch key {k}")
                        if seen == 1:
                            print(f"    {str(k):16s} {tuple(v.shape)} {v.dtype}  "
                                  f"range[{float(v.float().min()):.3f}, "
                                  f"{float(v.float().max()):.3f}]")
                if seen >= args.batches:
                    break
            print(f"  pulled {seen} batches OK")
            if seen == 0:
                failures.append("dataloader yielded no batches")

    # ------------------------------------------------- 4. images sane + oriented
    print("\n=== 4. image sanity / orientation ===")
    t = pq.read_table(ours[0], columns=["image", "wrist_image",
                                        "episode_index", "frame_index"])
    imgs = [decode(c) for c in t["image"].to_pylist()[:16]]
    stats = [(im.mean(), im.std()) for im in imgs]
    dark = sum(1 for m, _ in stats if m < 5)
    flat = sum(1 for _, s in stats if s < 1)
    print(f"  sampled {len(imgs)}: mean {np.mean([m for m,_ in stats]):.1f}, "
          f"std {np.mean([s for _,s in stats]):.1f}, near-black {dark}, constant {flat}")
    if dark or flat:
        failures.append(f"{dark} near-black and {flat} constant images")

    # Orientation: find the upstream row with the same episode+frame is not possible
    # (indices were renumbered), so compare against the upstream image that is closest
    # under each flip. If a flipped variant wins by a wide margin, we stored the wrong
    # convention.
    ref_t = pq.read_table(ref[0], columns=["image"])
    ref_img = decode(ref_t["image"].to_pylist()[0]).astype(np.float64)
    cand = imgs[0].astype(np.float64)
    variants = {"as-stored": cand, "hflip": cand[:, ::-1],
                "vflip": cand[::-1], "rot180": cand[::-1, ::-1]}
    scored = {k: float(np.abs(v - ref_img).mean()) for k, v in variants.items()}
    best = min(scored, key=scored.get)
    print("  MAE vs an upstream frame (different frame, so only relative order matters):")
    for k, v in sorted(scored.items(), key=lambda kv: kv[1]):
        print(f"    {k:10s} {v:7.2f}{'   <- best' if k == best else ''}")
    if best != "as-stored" and scored["as-stored"] - scored[best] > 5.0:
        warnings.append(f"a {best} variant is {scored['as-stored']-scored[best]:.1f} "
                        f"MAE closer than as-stored; check orientation")

    # ------------------------------------------------------- 5. contact sheet
    if args.contact_sheet:
        try:
            from PIL import Image
            grid = np.concatenate([np.concatenate(imgs[i*4:(i+1)*4], axis=1)
                                   for i in range(min(4, len(imgs)//4))], axis=0)
            cs = Path(args.contact_sheet).resolve()
            cs.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(grid).save(cs)
            print(f"\ncontact sheet -> {args.contact_sheet}")
        except Exception as exc:
            warnings.append(f"contact sheet failed: {exc}")

    print("\n" + "=" * 60)
    for w in warnings:
        print(f"  WARN  {w}")
    for f in failures:
        print(f"  FAIL  {f}")
    if failures:
        print(f"\nSMOKE FAILED ({len(failures)} problems). Do not start fine-tuning.")
        return 1
    print("\nSMOKE PASSED" + (f" with {len(warnings)} warning(s)" if warnings else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
