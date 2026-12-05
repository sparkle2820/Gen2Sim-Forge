#!/usr/bin/env python3
"""Report `approx_kl` / `clip_fraction` at their true per-element scale.

RLinf's `compute_ppo_actor_loss` divides a sum taken over a **broadcast** tensor
by `loss_mask.count_nonzero()`, which counts the **un-broadcast** mask. When
`reward_type: chunk_level` collapses the mask's last dim to 1 while
`logprob_type: token_level` keeps `ratio` at full `action_dim` width, the two
disagree and both metrics come out inflated by

    numel(mask broadcast to ratio) / count_nonzero(loss_mask)

Measured 84x on our LIBERO setup (12 action chunks x 7 action dims), verified
exactly on two independent ranks: reported 0.137518 vs true mean 0.001637.
Filed upstream as RLinf/RLinf#1471; this module makes our own numbers right
whether or not that lands.

## Why not just divide in the dashboard

Because the number that gets read is the number that gets believed. We chased a
"25x too large KL" for a while, changed the policy head because of it, and the
true per-element value had been ~0.002 the whole time. A gate has to be wired to
a quantity that means what its name says.

## Why the upstream metrics are LEFT IN PLACE

Renaming or overwriting `actor/approx_kl` would make our logs incomparable with
upstream's and with our own history, and would hide the discrepancy rather than
record it. So both are emitted:

    actor/approx_kl            upstream's value, untouched
    actor/approx_kl_norm       corrected for the normalizer mismatch  <- gate here
    actor/clip_fraction        upstream's value, untouched
    actor/clip_fraction_norm   true fraction, in [0, 1]
    actor/metric_inflation     the factor, so it is on the record every run
    actor/metric_width         elements the log-prob was ALREADY summed over

⚠️ `_norm` is NOT "per element". This fix corrects the NORMALIZER mismatch; it
cannot undo aggregation RLinf already did upstream. With
`logprob_type: chunk_level` the log-prob arrives as one scalar per sequence,
summed over `num_chunks * action_dim` (84 here), so `approx_kl_norm = 8.4` is
about 0.1 per element. Divide by `actor/metric_width`.

📌 The keys were called `_elem` at first and that name was a lie in exactly the
way this module exists to prevent: I read 8.4 against a per-token rule of thumb
of 0.5 and called a healthy run "violently unstable" -- the same category error
as the upstream bug it fixes.

⚠️ `approx_kl` is the k1 estimator `-mean(log_ratio)`, which is SIGNED. Even at
the corrected scale it can be negative and it scatters around zero; a single
step's value means little. That is a property of the estimator, not of this fix.

## The loss is not touched

`loss_mask_count` is also the loss's own normalizer, where its current meaning is
correct. This module only rescales entries of the returned metrics dict.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

# Metrics whose numerator ranges over the broadcast tensor while their
# denominator counts the un-broadcast mask. Both are divided by the same factor.
INFLATED_METRICS = {
    "actor/approx_kl": "actor/approx_kl_norm",
    "actor/clip_fraction": "actor/clip_fraction_norm",
}


def inflation_factor(ratio_like: Any, loss_mask: Any) -> float:
    """`numel(mask broadcast to ratio) / count_nonzero(mask)`; 1.0 when aligned.

    Derived from shapes rather than from a recomputed log-ratio on purpose:
    duplicating upstream's arithmetic here would be one more thing that can
    silently drift out of step with it.
    """
    import torch

    if loss_mask is None or ratio_like is None:
        return 1.0
    mask = loss_mask if isinstance(loss_mask, torch.Tensor) else torch.as_tensor(loss_mask)
    mask = mask.bool()
    shape = tuple(getattr(ratio_like, "shape", ratio_like))
    denom = int(mask.count_nonzero())
    if denom == 0:
        return 1.0
    if tuple(mask.shape) == shape:
        return 1.0
    try:
        numer = int(mask.expand(shape).count_nonzero())
    except RuntimeError:
        # Not broadcast-compatible: something other than the chunk/token
        # mismatch is going on, and guessing a factor would be worse than
        # leaving the numbers alone.
        return 1.0
    return numer / denom


def corrected_metrics(metrics: Mapping[str, Any], factor: float,
                      width: Optional[int] = None) -> dict:
    """Add the `_norm` entries. Always adds them, even when `factor == 1.0`.

    A metric that exists only sometimes is worse than one that is sometimes
    equal to its neighbour: downstream code would silently fall back to the
    inflated key on exactly the runs where the two differ.
    """
    out = dict(metrics)
    for src, dst in INFLATED_METRICS.items():
        if src in metrics:
            out[dst] = metrics[src] / factor
    out["actor/metric_inflation"] = factor
    if width is not None:
        out["actor/metric_width"] = float(width)
    return out


# `logprob_type: chunk_level` collapses [bsz, num_chunks, action_dim] to one
# scalar per sequence before we ever see it. 12 * 7 for LIBERO + TurboVLA.
_CHUNK_TIMES_ACTION_DIM = 84

_installed = False


def install(verbose: bool = True) -> bool:
    """Wrap `compute_ppo_actor_loss`. Idempotent; returns False if unavailable.

    Must run in every process that computes the loss -- under Ray that is the
    actor worker, not the driver. Load it from `sitecustomize`.
    """
    global _installed
    if _installed:
        return True
    try:
        import rlinf.algorithms.losses as losses
    except ImportError:
        if verbose:
            print("[metricfix] rlinf not importable; not installed", flush=True)
        return False

    original = losses.compute_ppo_actor_loss
    if getattr(original, "_metric_fix", False):
        _installed = True
        return True

    # ★ Refuse to wrap an upstream that already normalizes correctly.
    #
    # The factor is derived from SHAPES, which are the same whether or not
    # upstream divides by the expanded count. So with RLinf/RLinf#1475 applied,
    # wrapping would divide a correct number by 84 a second time -- and the
    # result would look plausible (a small KL is exactly what one hopes for),
    # which is the worst kind of wrong.
    if _upstream_already_normalizes(original):
        if verbose:
            print("[metricfix] upstream already normalizes by the expanded mask "
                  "(RLinf#1475 or equivalent); NOT wrapping -- doing so would "
                  "divide by the factor twice", flush=True)
        _installed = True
        return True

    def patched(*args, **kwargs):
        loss, metrics = original(*args, **kwargs)
        factor = 1.0
        try:
            lp = kwargs.get("logprobs")
            factor = inflation_factor(lp, kwargs.get("loss_mask"))
            # How many elements the log-prob already sums over, so a reader can
            # turn the reported KL into a per-element number instead of guessing.
            width = None
            if lp is not None and getattr(lp, "ndim", 0) <= 1:
                width = _CHUNK_TIMES_ACTION_DIM
        except Exception as exc:                              # noqa: BLE001
            # Loud, once: falling back silently would put us back to reading the
            # inflated number without knowing it.
            _warn_once(f"could not derive the factor ({type(exc).__name__}: {exc}); "
                       f"reporting _norm == raw")
        return loss, corrected_metrics(metrics, factor, width)

    patched._metric_fix = True                                # type: ignore[attr-defined]
    losses.compute_ppo_actor_loss = patched
    _installed = True
    if verbose:
        print("[metricfix] compute_ppo_actor_loss wrapped; gate on "
              "actor/approx_kl_norm / actor/metric_width", flush=True)
    return True


def _upstream_already_normalizes(fn) -> bool:
    """Does `compute_ppo_actor_loss` already use an expanded-mask denominator?

    Source inspection, because there is no behavioural way to tell: the inputs
    and output shapes are identical either way, and the only difference is a
    factor we would have to know in advance to detect. Conservative -- if the
    source cannot be read, assume NOT fixed and wrap, since an inflated metric
    is visible while a double-divided one is not.
    """
    import inspect

    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    # The fix hoists the expansion above the metric block and divides by its
    # count; both upstream's version and ours introduce a second mask count.
    markers = ("metrics_mask_count", "loss_mask_for_metrics.count_nonzero",
               "masked_mean(approx_kl", "expand_as(ratio).count_nonzero")
    return any(m in src for m in markers)


_warned: set = set()


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        import sys
        print(f"[metricfix] {msg}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    import sys

    ok = install()
    print("installed" if ok else "not installed (rlinf missing)")
    sys.exit(0 if ok else 1)
