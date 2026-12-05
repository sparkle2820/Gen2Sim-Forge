"""
torch_libero.py — pure-PyTorch alternative to the TensorFlow/RLDS data pipeline
(LIBERO fine-tuning only).

Motivation: the ONLY thing tensorflow is needed for in this repo is the RLDS
data loader (prismatic/vla/datasets/rlds/*), and its pins (tf 2.15 → numpy<2,
old protobuf, ...) are the root of the environment-conflict hell. This module
reproduces the OpenVLA sample format for the four LIBERO `*_no_noops` suites
using the HuggingFace parquet release `physical-intelligence/libero`.

IMPORTANT: this is not a sample-equivalent mirror of
`openvla/modified_libero_rlds`. For example, the official OpenVLA-OFT spatial
statistics contain 500 trajectories / 62,250 transitions, while the HF release
contains 432 / 52,970. Selecting this loader changes the training dataset and
therefore defines a separate experimental variant.

  * 1693 episodes total; libero_spatial = 432 eps / 52,970 transitions,
  * images are stored in the SAME orientation the eval side produces via
    `get_libero_image` (180°-rotated agentview) — verified visually against a
    fresh env render; no rotation is applied here.

Faithfully replicated RLDS semantics (audited from the tf pipeline):
  * libero_dataset_transform: action = [a[:6], invert(clip(a[6], 0, 1))];
    proprio = 8D state (EEF pos+euler 6 + gripper 2) used as-is,
  * BOUNDS_Q99 normalization: clip(2*(x-q01)/(q99-q01+1e-8)-1, -1, 1), action
    mask [True]*6+[False] (gripper dim stays raw 0/1), proprio all dims,
  * chunking with window_size=1, future_action_window_size=NUM_ACTIONS_CHUNK-1
    and `effective_traj_len = len - future` (the tail is DROPPED, not padded):
    each episode yields (len - chunk + 1) samples, chunk always fully real,
  * resize 256→resize_resolution with Lanczos (dlimp uses lanczos3),
  * image_aug: random_resized_crop(scale .9, ratio 1) → brightness(±0.2,
    additive) → contrast(0.8-1.2) → saturation(0.8-1.2) → hue(±0.05), in this
    fixed order (tf.image semantics; torchvision functional equivalents),
  * infinite stream with per-epoch reshuffle (RLDS repeats forever — finetune's
    single `for batch in dataloader` loop relies on it).

Data access uses HF `datasets` (pyarrow memory-mapped arrow, O(1) row access,
no tensorflow). Point `data_root_dir` at the hub-cache SNAPSHOT dir (the one
containing data/chunk-*/ and meta/tasks.jsonl) or set LIBERO_HF_LOCAL.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from prismatic.vla.constants import NUM_ACTIONS_CHUNK

# task_index → suite mapping of physical-intelligence/libero (verified against
# the HF metadata and LIBERO benchmark task languages).
SUITE_TASK_INDICES = {
    "libero_10_no_noops": set(range(0, 10)),
    "libero_goal_no_noops": set(range(10, 20)),
    "libero_object_no_noops": set(range(20, 30)),
    "libero_spatial_no_noops": set(range(30, 40)),
}
HF_EXPECTED_EPISODES = {
    "libero_spatial_no_noops": 432,
    "libero_object_no_noops": 454,
    "libero_goal_no_noops": 428,
    "libero_10_no_noops": 379,
}

ACTION_MASK = [True] * 6 + [False]  # gripper dim is NOT normalized


def _find_parquet_root(data_root_dir) -> Path:
    """Accept the snapshot dir itself, or fall back to $LIBERO_HF_LOCAL."""
    cands = [Path(p) for p in [data_root_dir, os.environ.get("LIBERO_HF_LOCAL", "")] if p]
    for c in cands:
        if (c / "meta" / "tasks.jsonl").exists() and (c / "data").exists():
            return c
    raise FileNotFoundError(
        f"No parquet LIBERO snapshot found (looked at {[str(c) for c in cands]}). "
        "Point --data_root_dir (or LIBERO_HF_LOCAL) at the hub-cache snapshot dir "
        "containing data/chunk-*/ and meta/tasks.jsonl."
    )


def _transform_actions(a: np.ndarray) -> np.ndarray:
    """libero_dataset_transform: keep dims 0-5, gripper := 1 - clip(a6, 0, 1)."""
    g = 1.0 - np.clip(a[:, -1:], 0.0, 1.0)
    return np.concatenate([a[:, :6], g], axis=1)


def _bounds_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray, mask) -> np.ndarray:
    normed = np.clip(2.0 * (x - q01) / (q99 - q01 + 1e-8) - 1.0, -1.0, 1.0)
    m = np.asarray(mask, dtype=bool)
    out = x.copy()
    out[..., m] = normed[..., m]
    return out


def save_dataset_statistics(dataset_statistics: Dict, run_dir) -> None:
    """TF-free drop-in for rlds.utils.data_utils.save_dataset_statistics."""
    out = {}
    for name, stats in dataset_statistics.items():
        s = json.loads(json.dumps(stats, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o))
        out[name] = s
    with open(Path(run_dir) / "dataset_statistics.json", "w") as f:
        json.dump(out, f, indent=2)


class TorchLIBERODataset(IterableDataset):
    """Infinite, reshuffling, tf-free equivalent of RLDSDataset for LIBERO."""

    def __init__(
        self,
        data_root_dir,
        data_mix: str,                        # e.g. "libero_spatial_no_noops"
        batch_transform,                      # the unchanged RLDSBatchTransform
        resize_resolution=(224, 224),
        shuffle_buffer_size: int = 0,         # unused (we do true per-epoch shuffles)
        train: bool = True,
        image_aug: bool = False,
        seed: int = 7,
    ) -> None:
        if data_mix not in SUITE_TASK_INDICES:
            raise ValueError(f"TorchLIBERODataset supports {list(SUITE_TASK_INDICES)}, got '{data_mix}'")
        warnings.warn(
            "TorchLIBERODataset uses physical-intelligence/libero, which is not "
            "sample-equivalent to openvla/modified_libero_rlds. Treat this as a "
            "separate training-data variant, not a transparent RLDS replacement.",
            UserWarning,
            stacklevel=2,
        )
        self.data_mix, self.batch_transform = data_mix, batch_transform
        self.resize_hw = tuple(resize_resolution)
        self.train, self.image_aug, self.seed = train, image_aug, seed

        root = _find_parquet_root(data_root_dir)
        import glob as _glob
        from datasets import load_dataset  # HF datasets: pyarrow only, no tf

        pq_files = sorted(_glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))
        assert pq_files, f"no parquet under {root}/data"
        full = load_dataset("parquet", data_files=pq_files, split="train")

        # --- fast columnar pass (no image decode): actions/state/episode ids --
        keep = SUITE_TASK_INDICES[data_mix]
        cols = full.select_columns(["actions", "state", "task_index", "episode_index"])
        task_idx = np.asarray(cols["task_index"], dtype=np.int64)
        row_in_suite = np.nonzero(np.isin(task_idx, list(keep)))[0]
        acts = _transform_actions(np.asarray(cols["actions"], dtype=np.float32)[row_in_suite])
        props = np.asarray(cols["state"], dtype=np.float32)[row_in_suite]
        ep_idx = np.asarray(cols["episode_index"], dtype=np.int64)[row_in_suite]
        self._global_rows = row_in_suite                       # suite-row -> full-dataset row

        # episode boundaries (rows are stored episode-contiguous)
        boundaries = np.nonzero(np.diff(ep_idx))[0] + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [len(ep_idx)]])
        n_eps = len(starts)
        exp = HF_EXPECTED_EPISODES[data_mix]
        assert n_eps == exp, f"{data_mix}: found {n_eps} episodes, expected {exp} (wrong/partial snapshot?)"

        # --- dataset statistics (identical fields to the RLDS json) -----------
        self.dataset_statistics = {
            data_mix: {
                "action": {
                    "mean": acts.mean(0).astype(np.float32),
                    "std": acts.std(0).astype(np.float32),
                    "max": acts.max(0).astype(np.float32),
                    "min": acts.min(0).astype(np.float32),
                    "q01": np.quantile(acts, 0.01, axis=0).astype(np.float32),
                    "q99": np.quantile(acts, 0.99, axis=0).astype(np.float32),
                    "mask": list(ACTION_MASK),
                },
                "proprio": {
                    "mean": props.mean(0).astype(np.float32),
                    "std": props.std(0).astype(np.float32),
                    "max": props.max(0).astype(np.float32),
                    "min": props.min(0).astype(np.float32),
                    "q01": np.quantile(props, 0.01, axis=0).astype(np.float32),
                    "q99": np.quantile(props, 0.99, axis=0).astype(np.float32),
                },
                "num_transitions": int(len(acts)),
                "num_trajectories": int(n_eps),
            }
        }
        st = self.dataset_statistics[data_mix]

        # --- pre-normalize actions & proprio ONCE (RLDS does it per-traj) -----
        self._acts = _bounds_q99(acts, st["action"]["q01"], st["action"]["q99"], ACTION_MASK)
        self._props = _bounds_q99(props, st["proprio"]["q01"], st["proprio"]["q99"], [True] * props.shape[1])

        # --- sample index: (suite_row_of_t) for every valid chunk start -------
        # RLDS: effective_traj_len = len - (chunk-1); tail dropped, never padded.
        chunk = NUM_ACTIONS_CHUNK
        samples = []
        for s, e in zip(starts, ends):
            n = (e - s) - (chunk - 1)
            if n > 0:
                samples.append(np.arange(s, s + n))
        self._samples = np.concatenate(samples)
        # image access view (decode only when a sample is drawn)
        self._imgs = full.select_columns(["image", "wrist_image"])

        # language lookup: task_index (per suite-row) -> instruction bytes
        langs = {}
        for line in open(root / "meta" / "tasks.jsonl"):
            r = json.loads(line)
            langs[int(r["task_index"])] = r["task"].encode()
        self._row_lang = np.asarray(
            [langs[int(t)] for t in task_idx[row_in_suite]], dtype=object
        )

    # ---- length = samples per epoch (stream itself is infinite) -------------
    def __len__(self) -> int:
        return len(self._samples)

    # ---- tf.image-faithful augmentation (fixed order) ------------------------
    def _augment(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = img.astype(np.float32) / 255.0
        h, w = x.shape[:2]
        # random_resized_crop scale=[.9,.9] ratio=[1,1]
        ch, cw = int(round(h * np.sqrt(0.9))), int(round(w * np.sqrt(0.9)))
        top = int(rng.integers(0, h - ch + 1)); left = int(rng.integers(0, w - cw + 1))
        x = x[top:top + ch, left:left + cw]
        t = torch.from_numpy(x).permute(2, 0, 1)
        t = torch.nn.functional.interpolate(t[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        # brightness: ADDITIVE delta (tf.image.random_brightness)
        t = t + float(rng.uniform(-0.2, 0.2))
        # contrast: (x - channel_mean) * c + channel_mean
        c = float(rng.uniform(0.8, 1.2))
        m = t.mean(dim=(1, 2), keepdim=True)
        t = (t - m) * c + m
        t = t.clamp(0, 1)
        from torchvision.transforms import functional as TF
        t = TF.adjust_saturation(t, float(rng.uniform(0.8, 1.2)))
        t = TF.adjust_hue(t, float(rng.uniform(-0.05, 0.05)))
        return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    def _make_sample(self, srow: int, rng: np.random.Generator) -> Dict[str, Any]:
        from PIL import Image
        chunk = NUM_ACTIONS_CHUNK
        grow = int(self._global_rows[srow])
        raw = self._imgs[grow]

        def prep(im) -> np.ndarray:
            if not isinstance(im, Image.Image):
                import io
                im = Image.open(io.BytesIO(im["bytes"]))
            im = im.convert("RGB")
            if im.size != (self.resize_hw[1], self.resize_hw[0]):
                im = im.resize((self.resize_hw[1], self.resize_hw[0]), Image.LANCZOS)
            arr = np.asarray(im, dtype=np.uint8)
            if self.image_aug and self.train:
                arr = self._augment(arr, rng)
            return arr

        rlds_batch = {
            "dataset_name": self.data_mix,
            "action": self._acts[srow: srow + chunk].astype(np.float32),
            "observation": {
                "image_primary": prep(raw["image"])[None],
                "image_wrist": prep(raw["wrist_image"])[None],
                "proprio": self._props[srow][None].astype(np.float32),
            },
            "task": {"language_instruction": self._row_lang[srow]},
        }
        return self.batch_transform(rlds_batch)

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        epoch = 0
        while True:
            rng = np.random.default_rng(self.seed + 100_003 * epoch + wid)
            order = np.random.default_rng(self.seed + epoch).permutation(self._samples) if self.train \
                else self._samples
            for srow in order[wid::nw]:
                yield self._make_sample(int(srow), rng)
            if not self.train:
                return
            epoch += 1
