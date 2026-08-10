"""Full pass: does the RLDS contain exactly the parquet's rows?

The per-episode spot check cannot catch a whole shard silently missing, or an
episode truncated during conversion.  273,062 is the number to hit.
"""
import glob
import pyarrow.parquet as pq
import tensorflow as tf
import tensorflow_datasets as tfds

D = "$TFDS_DATA_DIR/mj_warp_libero/1.0.0"
CORPUS = "$RUNS/runs_flow_mjwarp/mjwarp_domain_dataset_official"

b = tfds.builder_from_directory(builder_dir=D)
# count steps without decoding images -- decode_and_format would make this slow
ds = b.as_dataset(split="train", decoders={"steps": {"observation": {
    "image": tfds.decode.SkipDecoding(), "wrist_image": tfds.decode.SkipDecoding()}}})
n_ep = n_step = 0
for ep in ds:
    n_ep += 1
    n_step += int(ep["steps"].cardinality().numpy()) if ep["steps"].cardinality() >= 0 \
              else sum(1 for _ in ep["steps"])
n_parquet = sum(pq.ParquetFile(f).metadata.num_rows
                for f in glob.glob(CORPUS + "/data/**/*.parquet", recursive=True))
print("RLDS   : %d episodes, %d steps" % (n_ep, n_step))
print("parquet: %d rows" % n_parquet)
print("差值   : %d" % (n_step - n_parquet))
assert n_step == n_parquet, "step count mismatch -- frames lost or duplicated in conversion"
print("OK -- 逐帧数量一致")
