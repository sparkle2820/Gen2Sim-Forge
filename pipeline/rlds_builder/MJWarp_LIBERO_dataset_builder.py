"""RLDS builder for the MJWarp-rendered LIBERO corpus.

Derived from moojink/rlds_dataset_builder (MIT), commit 6174b0b, file
LIBERO_Spatial/LIBERO_Spatial_dataset_builder.py.  The FeaturesDict, the
MultiThreadedDatasetBuilder machinery and the RLDS emission are the upstream,
validated parts and are kept as-is.  ONLY the data source changes: HDF5 ->
our parquet corpus (physical-intelligence/libero schema, written by
build_mjwarp_demo_dataset.py with MJWarp-rendered images).

THREE deliberate departures from upstream, each of which would corrupt the
dataset silently if copied blindly:

1. NO 180-degree rotation.  Upstream does `images[i][::-1,::-1]` because LIBERO's
   HDF5 stores frames upside down on their platform.  Our parquet ALREADY holds
   policy-facing orientation (build_mjwarp_demo_dataset.py hflips before writing,
   to match the parquet convention).  Rotating again would leave the policy
   running on upside-down frames -- plausible actions, every episode failing.
   Asserted, not assumed: --verify_orientation cross-checks against a CPU render.

2. NO `joint_state`.  Upstream carries it; our parquet does not have it, and
   TurboVLA's loader (turbovla/data/libero_rlds.py) reads only
   observation.{image, wrist_image, state}.  Emitting zeros would be a silent
   lie, so the field is dropped from the FeaturesDict instead -- a consumer that
   wants it now fails loudly.

3. `language_instruction` comes from meta/tasks.jsonl via task_index, not from
   the filename.  Upstream parses the instruction out of the HDF5 filename; our
   corpus carries an authoritative index.  Missing index => hard failure, never
   an empty string.
"""

from typing import Any, Iterator, Tuple

import glob
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
import tensorflow_datasets as tfds
from PIL import Image

# This box cannot reach googleapis.com.  Without this, tfds spends 61 s per retry
# probing gs://tfds-data for a prebuilt dataset_info that cannot exist for a
# private dataset.  `_is_gcs_disabled` is the module flag tfds itself checks;
# there is no env var for it.
from tensorflow_datasets.core.utils import gcs_utils as _gcs_utils
_gcs_utils._is_gcs_disabled = True

from MJWarp_LIBERO.conversion_utils import MultiThreadedDatasetBuilder

# Root of the parquet corpus (data/<suite>/taskN.parquet + meta/tasks.jsonl).
CORPUS = os.environ.get(
    "MJWARP_RLDS_SOURCE",
    "$RUNS/runs_flow_mjwarp/mjwarp_domain_dataset_official",
)
IMAGE_SIZE = 256


def _task_map(corpus: str) -> dict:
    path = os.path.join(corpus, "meta", "tasks.jsonl")
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    m = {int(r["task_index"]): r["task"] for r in rows}
    if len(m) != 40:
        raise ValueError(
            f"{path} has {len(m)} entries, expected 40. A partial tasks.jsonl is "
            f"how a corpus ends up with rows whose task_index cannot be resolved.")
    return m


def _decode(cell) -> np.ndarray:
    """HF image cell -> HxWx3 uint8, already policy-facing (see departure 1)."""
    arr = np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"), dtype=np.uint8)
    if arr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected {IMAGE_SIZE}x{IMAGE_SIZE}, got {arr.shape[:2]}")
    return arr


def _generate_examples(paths) -> Iterator[Tuple[str, Any]]:
    """Yields one RLDS episode per LIBERO episode found in the given parquet files."""
    tasks = _task_map(CORPUS)

    def _episodes_in(path):
        table = pq.read_table(path)
        cols = {n: table.column(n).to_pylist() for n in
                ("image", "wrist_image", "state", "actions", "episode_index",
                 "frame_index", "task_index")}
        order = {}
        for i, ep in enumerate(cols["episode_index"]):
            order.setdefault(int(ep), []).append(i)
        for ep, idxs in order.items():
            # frame_index must be strictly increasing within an episode; if two
            # corpora were ever concatenated with overlapping episode ids this is
            # where it shows up, instead of as a mysterious training loss.
            f = [cols["frame_index"][i] for i in idxs]
            if any(b <= a for a, b in zip(f, f[1:])):
                raise ValueError(
                    f"{path} episode {ep}: frame_index not strictly increasing "
                    f"({f[:6]}...) -- overlapping episode_index between corpora?")
            yield ep, idxs, cols

    for path in paths:
        for ep, idxs, cols in _episodes_in(path):
            n = len(idxs)
            ti = int(cols["task_index"][idxs[0]])
            if ti not in tasks:
                raise KeyError(
                    f"{path} episode {ep}: task_index {ti} is absent from "
                    f"meta/tasks.jsonl -- refusing to emit an unlabelled episode.")
            command = tasks[ti]
            steps = []
            for k, row in enumerate(idxs):
                steps.append({
                    "observation": {
                        "image": _decode(cols["image"][row]),
                        "wrist_image": _decode(cols["wrist_image"][row]),
                        "state": np.asarray(cols["state"][row], dtype=np.float32),
                    },
                    "action": np.asarray(cols["actions"][row], dtype=np.float32),
                    "discount": 1.0,
                    "reward": float(k == n - 1),
                    "is_first": k == 0,
                    "is_last": k == n - 1,
                    "is_terminal": k == n - 1,
                    "language_instruction": command,
                })
            key = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}_ep{ep}"
            yield key, {"steps": steps, "episode_metadata": {"file_path": f"{path}#ep{ep}"}}


class MJWarpLIBERO(MultiThreadedDatasetBuilder):
    """MJWarp-rendered LIBERO demonstrations in RLDS."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "MJWarp-rendered images, original expert actions."}
    N_WORKERS = 8
    MAX_PATHS_IN_MEMORY = 4          # parquet shards are ~700 MB each
    PARSE_FCN = _generate_examples

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "image": tfds.features.Image(
                            shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Main camera, MJWarp-rendered, policy-facing orientation."),
                        "wrist_image": tfds.features.Image(
                            shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8,
                            encoding_format="jpeg",
                            doc="Wrist camera, MJWarp-rendered, policy-facing orientation."),
                        "state": tfds.features.Tensor(
                            shape=(8,), dtype=np.float32,
                            doc="EEF position (3) + axis-angle (3) + gripper (2); "
                                "taken from CPU MuJoCo, identical to the CPU corpus."),
                    }),
                    "action": tfds.features.Tensor(
                        shape=(7,), dtype=np.float32,
                        doc="Original expert action; unchanged from the CPU corpus."),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(),
                }),
            }))

    def _split_paths(self):
        paths = sorted(glob.glob(os.path.join(CORPUS, "data", "**", "*.parquet"),
                                 recursive=True))
        if not paths:
            raise FileNotFoundError(f"no parquet under {CORPUS}/data")
        return {"train": paths}
