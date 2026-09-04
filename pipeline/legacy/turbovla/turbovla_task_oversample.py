"""Per-task episode oversampling for TurboVLA's mixed-suite SFT trainer.

Why this exists (osc_matrix_damping_fix_20260828/FIX_REPORT.md §8.2, §9):
the RLDS corpus that trained `turbovla_step_2200.pth`
(`/root/tensorflow_datasets/mj_warp_libero/1.0.0`) has 33 episodes for
libero_10/t0 ("put both the alphabet soup and the tomato sauce in the
basket") against 49 for t1 ("put both the cream cheese box and the butter in
the basket") -- t1 is t0's exact scene-sharing sibling (LIVING_ROOM_SCENE2),
so this is the cleanest possible pair to compare. §7 of the same report
measured T0's own language-conditioning signal as weaker than T1's on an
identical frame (dx=0.057 vs 0.173) -- a real, measured asymmetry this
episode-count gap is a plausible (not yet proven) contributor to.

This module patches `turbovla.data.mixed_suite.LiberoMixedRLDSDataset` the
same way `turbovla/training/train_mixed.py` itself patches `trainer.py` --
by monkeypatching the class in place at import time, not by editing the
vendored TurboVLA checkout. This follows the precedent set by
`pipeline/scripts/rlinf_metric_fix.py` (see
`pipeline/upstream_patches/README.md`, "不打补丁也能用"): a runtime
monkeypatch, not a `git apply` diff, because there is no pinned-commit
`.patch` convention for `/root/TurboVLA` in this repo and the alternative
(hand-editing the vendored checkout) is exactly what that convention exists
to avoid.

⚠️ Read `pipeline/rlinf_run/README_oversample_t0_sweep.md` (next to the
launch script) before running a real training job with this: `docs/12
§6bis` already measured this exact 2200-step / mixed-suite-corpus recipe
regressing libero_10 by -6.0pp relative to the pre-finetune `spatial.pth`
baseline, concentrated in tasks with two DIFFERENT goal predicates (t9 -18
episodes, t3 -9, t8 -8, t2 -6) while t0/t1 themselves moved only slightly
(+2/+3) in that one earlier measurement. That result predates any
oversampling and predates this investigation's own fixes (matrix_damping,
freeze_worlds_on_success, newton_pivot_floor) -- it is not proof this sweep
will repeat it, but it is a real, on-record reason a fixed epoch count must
not be picked by feel: every checkpoint this sweep produces has to be
validated against the FULL libero_10 suite (not just t0) before being
trusted, because this exact recipe has a documented history of quietly
regressing tasks that were not the one being watched.
"""
from __future__ import annotations

import os

import numpy as np
import tensorflow_datasets as tfds

from turbovla.data.mixed_suite import LiberoMixedRLDSDataset


def weighted_repeat_count(weight: float, rng: np.random.Generator) -> int:
    """floor(weight) copies always, plus one more on a Bernoulli(frac) draw.

    Pulled out as a standalone function so `test_turbovla_task_oversample.py`
    can pin its statistics without constructing a real TFDS-backed dataset
    instance (which needs a live corpus directory and a stats JSON).
    weight=1.0 (the default for every task this sweep does not name) must
    reduce to "always exactly 1 repeat, no randomness consulted" -- that is
    what makes this a strict superset of stock behaviour rather than a
    different sampling scheme applied uniformly.
    """
    if weight < 0.0:
        raise ValueError(f"oversample weight must be >= 0, got {weight}")
    repeats = int(np.floor(weight))
    fraction = weight - repeats
    if fraction > 0.0 and rng.random() < fraction:
        repeats += 1
    return repeats


def _decode_language(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        # Scalar string tensors sometimes arrive as a 0-d or (1,) array.
        return _decode_language(value.reshape(-1)[0])
    return str(value)


class LiberoMixedRLDSDatasetOversampled(LiberoMixedRLDSDataset):
    """Same dataset, with per-task episode repetition applied per pass.

    `oversample_weights` maps the exact `language_instruction` string (as
    stored in the corpus, i.e. `task.language` at build time -- see
    `pipeline/scripts/build_mjwarp_demo_dataset.py`) to a float multiplier.
    A weight of 1.0 (or an instruction absent from the map) reproduces
    stock behaviour bit-for-bit: `floor(1.0)=1` repeat, 0 fractional part,
    so every episode is yielded exactly once, exactly like the parent class.
    A weight of 1.5 yields each matching episode once always, plus a second
    copy on a per-episode Bernoulli(0.5) draw -- so the *expected* count
    scales by 1.5 without hand-picking which specific episodes get doubled.

    The default target (`t0 -> 49/33`) raises libero_10/t0's expected
    per-pass count from 33 to ~49, matching t1 -- the two tasks that share
    LIVING_ROOM_SCENE2. It does not touch anything else; every other task's
    weight is implicitly 1.0. Override via `--oversample_language_weights`
    (see the launch script) to sweep a different target.
    """

    #: instruction text -> multiplier. Overridable per-instance in __init__.
    DEFAULT_WEIGHTS: dict[str, float] = {
        "put both the alphabet soup and the tomato sauce in the basket": 49.0 / 33.0,
    }

    def __init__(self, *args, oversample_weights: dict[str, float] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.oversample_weights = dict(
            self.DEFAULT_WEIGHTS if oversample_weights is None else oversample_weights
        )
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[oversample] weights={self.oversample_weights}", flush=True)

    def _episode_weight(self, episode) -> float:
        steps = list(episode["steps"])
        if not steps:
            return 1.0
        language = _decode_language(steps[0]["language_instruction"])
        return float(self.oversample_weights.get(language, 1.0))

    def _iter_mixed_episodes(self, epoch_seed, rank, world_size, worker_info):
        # Deliberately a *separate* RNG stream from the one the parent uses
        # for `dataset.shuffle(seed=epoch_seed, ...)` -- reusing epoch_seed
        # directly here would correlate which episodes get the extra
        # fractional copy with the shuffle draw itself. XOR with a fixed
        # odd constant is enough decorrelation for this purpose (this
        # controls *how many* copies, the parent's shuffle still controls
        # *order*, and both are already caller-provided-seed-deterministic).
        rng = np.random.default_rng(epoch_seed ^ 0x5EED_7A5)
        for episode in super()._iter_mixed_episodes(epoch_seed, rank, world_size, worker_info):
            weight = self._episode_weight(episode)
            repeats = weighted_repeat_count(weight, rng)
            for _ in range(repeats):
                yield episode


def install(oversample_weights: dict[str, float] | None = None) -> None:
    """Call before constructing the dataset: patches train_mixed's dataset
    class to the oversampled subclass, matching the exact monkeypatch idiom
    `turbovla/training/train_mixed.py` already uses for `trainer.LiberoRLDSDataset`.
    """
    import turbovla.training.train_mixed as train_mixed

    class _Patched(LiberoMixedRLDSDatasetOversampled):
        def __init__(self, *args, **kwargs):
            active_args = train_mixed.trainer._ACTIVE_TRAIN_ARGS
            super().__init__(
                *args,
                dataset_dirs=active_args.dataset_dirs,
                stats_path=active_args.stats_path,
                stats_key=active_args.stats_key,
                normalize_binary_gripper=active_args.normalize_binary_gripper,
                oversample_weights=oversample_weights,
                **kwargs,
            )

    train_mixed.trainer.LiberoRLDSDataset = _Patched
    print(f"[oversample] installed, weights={oversample_weights or LiberoMixedRLDSDatasetOversampled.DEFAULT_WEIGHTS}",
          flush=True)


__all__ = [
    "LiberoMixedRLDSDatasetOversampled",
    "install",
    "_decode_language",
    "weighted_repeat_count",
]
