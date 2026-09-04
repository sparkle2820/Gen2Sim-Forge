#!/usr/bin/env python3
"""Build a "co-adapt then revert" checkpoint: keep the co-adapted encoders, put
the original action decoder back.

The method
----------
Fine-tuning the whole Flow+Qwen policy on in-domain MJWarp data for ~1 epoch
improves the vision/text encoders and *degrades* the UNet action decoder. Taking
the co-adapted encoders and restoring the pre-fine-tune UNet keeps the gain and
discards the damage:

    L4@384, libero_spatial/0, k=10 reps
      cp1400 baseline                    166.4 / 384  (43.3%)
      co-adapt 1 epoch, revert UNet      300.6 / 384  (78.3%)   +34.95pp

Both checkpoints hold a bit-identical UNet; only the encoders differ.

Why the revert is not just "freeze the UNet instead"
----------------------------------------------------
Measured, same protocol:

      freeze UNet, train encoders  1 epoch   136.0 / 384  (35.4%)  -7.9pp
      freeze UNet, train encoders 30 epochs  192.4 / 384  (50.1%)  +6.8pp
      co-adapt 1 epoch, revert UNet         300.6 / 384  (78.3%) +35.0pp

Freezing for one epoch is *worse than not training at all*, and thirty epochs
(15x the compute) recovers only 19% of the effect. The UNet has to move during
training -- its motion is the signal the encoders learn against. Reverting is
the cleanup, not the mechanism. See docs/05.

What this script checks (and why each check exists)
---------------------------------------------------
* The donor part lands bit-identically. A surgery that silently half-applies
  produces a checkpoint that still runs and still scores something.
* The *other* parts actually differ from the donor. If they match too, the
  fine-tune was a no-op and the "surgery" is an expensive copy -- we burned
  3h46m on a frozen-UNet run before checking this on the co-adapt path.
* Provenance is written into the output. Numbers get quoted months later; a
  checkpoint that cannot say what it was built from is not usable as evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

# The parameter groups a Flow+Qwen checkpoint stores as separate top-level keys.
# `args`/`epoch`/optimiser state are metadata, not parameter groups.
PARAM_GROUPS = ("noise_pred_net", "vision_encoder", "text_encoder_lora")

# Keys copied from the donor alongside the reverted part. `args` carries the
# architecture description; a reverted UNet paired with the fine-tune's `args`
# has produced silent shape mismatches at load time.
DONOR_METADATA = ("args",)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def max_abs_diff(a: dict, b: dict) -> tuple[float, int, int]:
    """Largest elementwise gap between two state dicts, plus compared/missing counts."""
    worst = 0.0
    compared = 0
    missing = 0
    for key, ta in a.items():
        tb = b.get(key)
        if tb is None:
            missing += 1
            continue
        if not torch.is_tensor(ta) or not torch.is_tensor(tb):
            continue
        if ta.shape != tb.shape:
            raise SystemExit(
                f"shape mismatch on '{key}': donor {tuple(ta.shape)} vs "
                f"co-adapted {tuple(tb.shape)} -- these are not the same architecture"
            )
        worst = max(worst, (ta.float() - tb.float()).abs().max().item())
        compared += 1
    return worst, compared, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coadapted", required=True, type=Path,
                    help="checkpoint after in-domain fine-tuning (supplies the encoders)")
    ap.add_argument("--donor", required=True, type=Path,
                    help="pre-fine-tune checkpoint (supplies the reverted part)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--part", default="noise_pred_net", choices=PARAM_GROUPS,
                    help="parameter group to take from the donor (default: the UNet)")
    ap.add_argument("--allow-noop", action="store_true",
                    help="permit an output whose non-reverted parts equal the donor's "
                         "(i.e. the fine-tune changed nothing). Off by default: that "
                         "state means the training run did not happen.")
    args = ap.parse_args(argv)

    for p in (args.coadapted, args.donor):
        if not p.is_file():
            raise SystemExit(f"missing checkpoint: {p}")

    donor = torch.load(args.donor, map_location="cpu", weights_only=False)
    co = torch.load(args.coadapted, map_location="cpu", weights_only=False)

    for name, ck, path in (("donor", donor, args.donor),
                           ("co-adapted", co, args.coadapted)):
        if args.part not in ck:
            raise SystemExit(f"{name} checkpoint {path} has no '{args.part}' "
                             f"(top-level keys: {sorted(ck)})")

    # Architecture compatibility, checked BEFORE the overwrite. Afterwards it is
    # unverifiable: the output's part IS the donor's, so comparing them always
    # agrees no matter how incompatible the two checkpoints were. The surgery
    # only means something if both sides are the same architecture -- otherwise
    # we are pairing one model's encoders with another model's decoder.
    donor_part, co_part = donor[args.part], co[args.part]
    only_donor = sorted(set(donor_part) - set(co_part))
    only_co = sorted(set(co_part) - set(donor_part))
    if only_donor or only_co:
        raise SystemExit(
            f"'{args.part}' key sets differ -- not the same architecture.\n"
            f"  donor-only ({len(only_donor)}): {only_donor[:5]}\n"
            f"  co-adapted-only ({len(only_co)}): {only_co[:5]}")
    for key in donor_part:
        td, tc = donor_part[key], co_part[key]
        if torch.is_tensor(td) and torch.is_tensor(tc) and td.shape != tc.shape:
            raise SystemExit(
                f"shape mismatch on '{args.part}.{key}': donor {tuple(td.shape)} vs "
                f"co-adapted {tuple(tc.shape)} -- these are not the same architecture, "
                f"so the co-adapted encoders do not belong with the donor decoder")

    out = copy.deepcopy(co)
    out[args.part] = copy.deepcopy(donor[args.part])
    for key in DONOR_METADATA:
        if key in donor:
            out[key] = copy.deepcopy(donor[key])

    # --- check 1: the reverted part is bit-identical to the donor's -------------
    worst, compared, missing = max_abs_diff(donor[args.part], out[args.part])
    if worst != 0.0 or missing:
        raise SystemExit(f"surgery failed: '{args.part}' differs from donor "
                         f"(max {worst:.6g}, {missing} missing of {compared})")
    print(f"[ok] {args.part}: {compared} tensors bit-identical to donor")

    # --- check 2: something else actually moved --------------------------------
    others = [g for g in PARAM_GROUPS if g != args.part and g in out and g in donor]
    moved = []
    for group in others:
        gw, gc, _ = max_abs_diff(donor[group], out[group])
        state = "moved" if gw > 0 else "IDENTICAL to donor"
        print(f"[{'ok' if gw > 0 else '!!'}] {group}: max|diff| vs donor = "
              f"{gw:.6g} over {gc} tensors -- {state}")
        if gw > 0:
            moved.append(group)
    if not moved and not args.allow_noop:
        raise SystemExit(
            "refusing to write: every non-reverted group is identical to the donor, "
            "so this checkpoint is a copy of the donor and the fine-tune produced "
            "nothing. Re-check that training actually ran (pass --allow-noop to "
            "override if this is intentional).")

    # --- provenance -------------------------------------------------------------
    out["surgery"] = {
        "method": "co-adapt then revert",
        "reverted_part": args.part,
        "donor": str(args.donor),
        "donor_sha256": sha256(args.donor),
        "coadapted": str(args.coadapted),
        "coadapted_sha256": sha256(args.coadapted),
        "coadapted_epoch": co.get("epoch"),
        "groups_kept_from_coadapted": moved,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"[ok] wrote {args.out}")
    print(f"[ok] sha256 {sha256(args.out)}")
    print(json.dumps(out["surgery"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
