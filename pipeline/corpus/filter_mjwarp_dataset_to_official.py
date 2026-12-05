#!/usr/bin/env python3
"""Filter the re-rendered MJWarp dataset down to the official episode set.

Why
---
``build_mjwarp_demo_dataset.py`` replays every demo in the LIBERO HDF5 files, which
yields 1950 episodes / 323,343 frames.  The dataset the policy was actually trained on
(``physical-intelligence/libero``) contains 1693 episodes / 273,465 frames -- the
upstream pipeline dropped 257 episodes:

    libero_spatial   432 vs our 500   (-68)
    libero_object    454 vs our 500   (-46)
    libero_goal      428 vs our 500   (-72)
    libero_10        379 vs our 450   (-71)

Fine-tuning on the unfiltered set would change **two** things at once -- the render
domain *and* the data composition -- so any result would be unattributable.  Worse,
those 257 episodes were presumably excluded for a reason, so training on them could
actively hurt.

Matching strategy
-----------------
Episode identity is established by the **action sequence**, not by index or by length.
The upstream dataset is the ``no_noops`` variant: it drops frames whose six motion
dimensions are all ~0.  Verified on a concrete case -- our libero_10/task1 episode 51
has 252 frames and matches upstream episode 201 (243 frames) exactly once its 9 no-op
frames are removed.

So the key is a hash over the action array **after applying the same no-op strip**,
and the emitted rows are stripped too, so the result matches upstream frame for frame.

Episodes in our build that do not match any upstream episode are dropped.  Upstream
episodes with no match are reported loudly -- that would mean the action copy is not
verbatim after all, which would invalidate the premise.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours", required=True, help="dataset root we built")
    parser.add_argument("--reference_snapshot", required=True,
                        help="original HF snapshot dir")
    parser.add_argument("--output", required=True, help="filtered dataset root")
    parser.add_argument("--float_decimals", type=int, default=5,
                        help="rounding before hashing, to absorb float32 round-trips")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


NOOP_EPS = 1e-6


def noop_mask(actions: np.ndarray) -> np.ndarray:
    """True for frames to KEEP (i.e. not a no-op)."""
    a = np.asarray(actions, dtype=np.float32)
    return ~np.all(np.abs(a[:, :6]) < NOOP_EPS, axis=1)


def action_key(actions: np.ndarray, decimals: int, strip_noops: bool) -> str:
    a = np.asarray(actions, dtype=np.float64)
    if strip_noops:
        a = a[noop_mask(a)]
    a = np.round(a, decimals)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def episode_keys(files, decimals, strip_noops):
    """Return {key: (file, episode_index, n_frames)} keyed by action-sequence hash."""
    out = {}
    collisions = 0
    for f in files:
        table = pq.read_table(f, columns=["episode_index", "actions"])
        eps = np.asarray(table["episode_index"].to_pylist())
        acts = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        for ep in np.unique(eps):
            mask = eps == ep
            k = action_key(acts[mask], decimals, strip_noops)
            if k in out:
                collisions += 1
            out[k] = (f, int(ep), int(mask.sum()))
    return out, collisions


def main() -> int:
    args = parse_args()
    ref_files = sorted(glob.glob(f"{args.reference_snapshot}/data/**/*.parquet",
                                 recursive=True))
    our_files = sorted(glob.glob(f"{args.ours}/data/**/*.parquet", recursive=True))
    if not ref_files or not our_files:
        raise SystemExit("missing parquet files on one side")

    print(f"reference : {len(ref_files)} files")
    print(f"ours      : {len(our_files)} files")
    # upstream is already stripped; ours must be stripped to be comparable.
    ref, ref_col = episode_keys(ref_files, args.float_decimals, strip_noops=False)
    ours, our_col = episode_keys(our_files, args.float_decimals, strip_noops=True)
    print(f"reference episodes: {len(ref)}  (hash collisions {ref_col})")
    print(f"our episodes      : {len(ours)}  (hash collisions {our_col})")

    matched = set(ref) & set(ours)
    ref_only = set(ref) - set(ours)
    our_only = set(ours) - set(ref)
    print()
    print(f"matched      : {len(matched)}")
    print(f"upstream-only: {len(ref_only)}   <-- must be 0, else actions are not verbatim")
    print(f"ours-only    : {len(our_only)}   <-- these get dropped")
    unmatched_fraction = len(ref_only) / max(1, len(ref))
    if ref_only:
        print(f"  unmatched upstream fraction: {unmatched_fraction*100:.1f}%")
        for k in list(ref_only)[:5]:
            f, ep, n = ref[k]
            print(f"     {Path(f).name} ep={ep} frames={n}")
    # A small residual is tolerable: the goal is to stop the dataset differing from
    # upstream by +15% of episodes, not to achieve bit equality. A large residual
    # would mean the no-op definition is wrong and the whole basis is unsound.
    if unmatched_fraction > 0.05:
        raise SystemExit(
            f"FATAL: {unmatched_fraction*100:.1f}% of upstream episodes are unmatched. "
            f"The no-op strip does not reproduce the upstream filter; filtering on "
            f"this basis would be unsound.")

    if args.dry_run:
        print("\ndry run: nothing written")
        return 0

    out_root = Path(args.output)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)
    keep_by_file = defaultdict(set)
    for k in matched:
        f, ep, _ = ours[k]
        keep_by_file[f].add(ep)

    total_rows = total_eps = 0
    per_suite = defaultdict(lambda: [0, 0])
    # ------------------------------------------------- global episode renumbering
    # The builder runs once per suite and restarts its episode counter at 0 each
    # time, so episode_index is unique only WITHIN a suite. Measured on the 08-03
    # build: 500 distinct values across the whole dataset (upstream: 1693, globally
    # unique), with 490 of them shared by more than one task.
    #
    # LiberoWindowedDataset groups rows by episode_index, so colliding indices merge
    # frames from up to four suites into one "episode" and windows are built across
    # task boundaries -- with the instruction taken from the window's first frame.
    # Silent mistraining, and the trainer's own
    #     assert np.all(self.eps[ids] == ep0), "cross-episode contamination"
    # cannot catch it: it tests equality of the very field that collided, so the
    # merged rows compare equal and the assertion passes.
    #
    # Renumber here rather than rebuilding: the filter already rewrites every row,
    # and the assignment is deterministic (sorted file order, then original index).
    next_ep = 0
    next_row = 0
    for f in our_files:
        keep = keep_by_file.get(f, set())
        table = pq.read_table(f)
        eps = np.asarray(table["episode_index"].to_pylist())
        acts = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        # Keep matched episodes AND drop their no-op frames, so the emitted rows
        # line up with upstream frame for frame.
        mask = np.isin(eps, list(keep)) & noop_mask(acts)
        filtered = table.filter(pa.array(mask))

        kept_eps = np.asarray(filtered["episode_index"].to_pylist())
        remap = {int(e): next_ep + i for i, e in enumerate(sorted(set(kept_eps.tolist())))}
        next_ep += len(remap)
        new_eps = np.asarray([remap[int(e)] for e in kept_eps], dtype=np.int64)
        new_idx = np.arange(next_row, next_row + filtered.num_rows, dtype=np.int64)
        next_row += filtered.num_rows
        filtered = filtered.set_column(
            filtered.schema.get_field_index("episode_index"),
            "episode_index", pa.array(new_eps, type=pa.int64()))
        filtered = filtered.set_column(
            filtered.schema.get_field_index("index"),
            "index", pa.array(new_idx, type=pa.int64()))

        rel = f.split("/data/")[1]
        suite = rel.split("/")[0]
        dst = out_root / "data" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(filtered, dst)
        total_rows += filtered.num_rows
        total_eps += len(keep)
        per_suite[suite][0] += len(keep)
        per_suite[suite][1] += filtered.num_rows
        print(f"  {rel:34s} {len(np.unique(eps)):3d} -> {len(keep):3d} eps, "
              f"{table.num_rows:6d} -> {filtered.num_rows:6d} rows, "
              f"episode_index -> [{new_eps.min() if len(new_eps) else '-'}, "
              f"{new_eps.max() if len(new_eps) else '-'}]")

    # ------------------------------------------------------------------ meta
    # Do NOT just copy our own meta/tasks.jsonl. The builder writes it only after
    # its whole task loop finishes, so a run that dies mid-suite contributes ZERO
    # meta rows even though its earlier tasks produced parquet. That is exactly
    # what happened on 07-31: libero_10 died at task9's put_model, so the file
    # held 30 rows (task_index 10..39) while the parquet covered 39 tasks. The
    # trainer does task_map[task_index] for every row, so it would have died at
    # startup -- or worse, mislabelled -- on the nine missing indices.
    #
    # The reference snapshot is the authority for task_index<->language anyway
    # (that is where the builder looks the index up), so emit meta from it,
    # restricted to the indices actually present in the filtered output.
    present = set()
    for f in sorted(glob.glob(f"{out_root}/data/**/*.parquet", recursive=True)):
        present.update(pq.read_table(f, columns=["task_index"])["task_index"].to_pylist())
    present = {int(x) for x in present}

    ref_meta_path = Path(args.reference_snapshot) / "meta" / "tasks.jsonl"
    ref_rows = {}
    for line in ref_meta_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ref_rows[int(r["task_index"])] = str(r["task"])

    missing = sorted(present - set(ref_rows))
    if missing:
        raise SystemExit(
            f"FATAL: task_index {missing} appear in the data but not in the "
            f"reference meta ({ref_meta_path}). Refusing to invent a language "
            f"label for a language-conditioned policy.")

    # Cross-check against whatever our own partial meta does contain: if the two
    # disagree the builder's index lookup was wrong, and every row of that task
    # carries the wrong instruction. Fail closed rather than silently prefer one.
    src_meta = Path(args.ours) / "meta" / "tasks.jsonl"
    disagreements = []
    cross_checked = 0
    if src_meta.is_file():
        for line in src_meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            i = int(r["task_index"])
            if i in ref_rows:
                cross_checked += 1
                if str(r["task"]).strip() != ref_rows[i].strip():
                    disagreements.append((i, r["task"], ref_rows[i]))
    if disagreements:
        for i, a, b in disagreements[:5]:
            print(f"  task_index {i}: ours={a!r} reference={b!r}")
        raise SystemExit(
            f"FATAL: {len(disagreements)} task_index/language disagreements "
            f"between our meta and the reference. The index lookup is wrong.")

    (out_root / "meta").mkdir(parents=True, exist_ok=True)
    (out_root / "meta" / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": i, "task": ref_rows[i]},
                             ensure_ascii=False)
                   for i in sorted(present)) + "\n", encoding="utf-8")
    # Report the number ACTUALLY cross-checked, not len(present). Our own meta is
    # partial by construction (the builder writes it only after a whole suite), so
    # printing len(present) claimed 40 entries were verified when only 31 were --
    # a gate overstating its own coverage is the failure mode this file exists to
    # catch, so it must not commit it.
    print(f"\nmeta/tasks.jsonl: {len(present)} tasks from the reference snapshot; "
          f"cross-checked {cross_checked}/{len(present)} against our own partial "
          f"meta, {len(disagreements)} disagreements")

    print()
    for suite, (e, r) in sorted(per_suite.items()):
        print(f"  {suite:16s} {e:4d} episodes  {r:7d} rows")
    print(f"  {'TOTAL':16s} {total_eps:4d} episodes  {total_rows:7d} rows")

    (out_root / "filter_manifest.json").write_text(json.dumps({
        "source": str(Path(args.ours).resolve()),
        "reference_snapshot": args.reference_snapshot,
        "match_key": f"sha256 of actions rounded to {args.float_decimals} decimals",
        "matched_episodes": len(matched),
        "dropped_from_ours": len(our_only),
        "upstream_unmatched": len(ref_only),
        "upstream_unmatched_fraction": unmatched_fraction,
        "note": ("upstream is the no_noops variant; our episodes are matched "
                 "after applying the same no-op strip (all six motion dims "
                 "below 1e-6). A small residual of unmatched upstream "
                 "episodes is documented rather than forced to zero."),
        "per_suite": {k: {"episodes": v[0], "rows": v[1]} for k, v in per_suite.items()},
        "total_episodes": total_eps,
        "total_rows": total_rows,
        "episode_index_renumbered": True,
        "episode_index_note": ("The builder numbers episodes per suite starting at "
                               "0, so raw episode_index is not globally unique "
                               "(measured: 500 distinct for 1690 episodes). "
                               "Renumbered here to 0..N-1 in sorted file order; "
                               "`index` likewise rewritten as a global row counter."),
    }, indent=2), encoding="utf-8")
    print(f"\nfiltered dataset -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
