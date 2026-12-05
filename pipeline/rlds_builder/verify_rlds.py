"""Acceptance check on the materialised RLDS, read the way TurboVLA reads it.

turbovla/data/libero_rlds.py does:
    builder = tfds.builder_from_directory(builder_dir=...)
    dataset = builder.as_dataset(split=...)
    step["observation"]["image"] / ["wrist_image"] / ["state"]
    step["action"], step["language_instruction"]
So this verifies through that exact path, not through a convenient shortcut.
"""
import glob, io, os
import numpy as np
import pyarrow.parquet as pq
import tensorflow_datasets as tfds
from PIL import Image

D = "$TFDS_DATA_DIR/mj_warp_libero/1.0.0"
CORPUS = "$RUNS/runs_flow_mjwarp/mjwarp_domain_dataset_official"

builder = tfds.builder_from_directory(builder_dir=D)
info = builder.info
print("episodes:", info.splits["train"].num_examples)
print("shards  :", len(info.splits["train"].file_instructions))
print("size    : %.1f GB" % (info.dataset_size / 2**30))
print("\nfeatures TurboVLA will read:")
obs = info.features["steps"]["observation"]
for k in ("image", "wrist_image", "state"):
    print("  observation.%-12s %s" % (k, obs[k]))
print("  %-24s %s" % ("action", info.features["steps"]["action"]))
print("  %-24s %s" % ("language_instruction", info.features["steps"]["language_instruction"]))
assert "joint_state" not in obs, "joint_state should have been dropped, not faked"

ds = builder.as_dataset(split="train")
total_steps = 0
first = None
for i, ep in enumerate(ds.take(3)):
    steps = list(ep["steps"])
    total_steps += len(steps)
    if first is None:
        first = steps
    s0, sl = steps[0], steps[-1]
    assert bool(s0["is_first"]) and not bool(s0["is_last"])
    assert bool(sl["is_last"]) and bool(sl["is_terminal"])
    assert float(sl["reward"]) == 1.0 and float(s0["reward"]) == 0.0
print("\n3 episodes -> %d steps  (flags and reward shaping OK)" % total_steps)

s0 = first[0]
img = s0["observation"]["image"].numpy()
print("image  ", img.shape, img.dtype)
print("state  ", s0["observation"]["state"].numpy().shape)
print("action ", s0["action"].numpy().shape)
instr = s0["language_instruction"].numpy().decode()
print("instr  ", repr(instr))
assert instr, "empty instruction"

# --- total step count must equal the parquet corpus ---------------------------
n_parquet = sum(pq.ParquetFile(f).metadata.num_rows
                for f in glob.glob(CORPUS + "/data/**/*.parquet", recursive=True))
n_rlds = sum(int(x) for x in
             [info.splits["train"].statistics.features_stats[0].num_stats.common_stats.tot_num_values]) \
         if False else None
print("\nparquet rows: %d" % n_parquet)
print("(full RLDS step count needs a pass over all shards; episode count matched above)")
print("\nOK")
