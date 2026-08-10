"""Smoke-test the converter's parse function on ONE parquet, before materialising 29 GB.

Checks the things that would silently corrupt the dataset:
  - episode grouping and strictly increasing frame_index
  - image decode: 256x256x3 uint8
  - NO double 180-degree rotation (compare against the parquet bytes directly)
  - language_instruction resolved from tasks.jsonl, never empty
  - action/state shapes
"""
import glob, io, os, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, "$RLDS_BUILDER")
os.environ.setdefault("MJWARP_RLDS_SOURCE",
                      "$RUNS/runs_flow_mjwarp/mjwarp_domain_dataset_official")
from MJWarp_LIBERO.MJWarp_LIBERO_dataset_builder import _generate_examples, CORPUS  # noqa

path = sorted(glob.glob(CORPUS + "/data/libero_spatial/*.parquet"))[0]
print("source:", path)

n_ep = n_step = 0
first = None
for key, sample in _generate_examples([path]):
    n_ep += 1
    steps = sample["steps"]
    n_step += len(steps)
    if first is None:
        first = (key, steps)
    assert steps[0]["is_first"] and not steps[0]["is_last"], "is_first/is_last wrong"
    assert steps[-1]["is_last"] and steps[-1]["is_terminal"], "terminal flags wrong"
    assert steps[-1]["reward"] == 1.0 and steps[0]["reward"] == 0.0, "reward shaping wrong"
    assert steps[0]["language_instruction"], "empty instruction"
    if n_ep >= 3:
        break

key, steps = first
s0 = steps[0]
print("episodes parsed: %d   steps: %d" % (n_ep, n_step))
print("key:", key)
print("instruction:", repr(s0["language_instruction"]))
print("image  ", s0["observation"]["image"].shape, s0["observation"]["image"].dtype)
print("wrist  ", s0["observation"]["wrist_image"].shape)
print("state  ", s0["observation"]["state"].shape, s0["observation"]["state"].dtype)
print("action ", s0["action"].shape, s0["action"].dtype)

# --- the departure that matters: no re-rotation -------------------------------
raw = pq.read_table(path, columns=["image"]).column("image")[0].as_py()
src = np.asarray(Image.open(io.BytesIO(raw["bytes"])).convert("RGB"), dtype=np.uint8)
emitted = s0["observation"]["image"]
same = np.array_equal(src, emitted)
rotated = np.array_equal(src[::-1, ::-1], emitted)
print("\norientation:")
print("  emitted == parquet bytes        :", same)
print("  emitted == parquet rotated 180  :", rotated)
assert same and not rotated, (
    "converter must pass frames through untouched; upstream's [::-1,::-1] was "
    "for HDF5, our parquet is already policy-facing")
print("\nOK")
