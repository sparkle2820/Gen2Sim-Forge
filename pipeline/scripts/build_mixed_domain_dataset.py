"""Mixed-domain dataset, take 2: renumber instead of symlink.

Take 1 symlinked both corpora into one root and the trainer died with
`frame_index not increasing`.  Cause: LiberoWindowedDataset groups rows purely
by `episode_index`, and the two corpora share numbering almost exactly
(mjwarp 0..1689, upstream 0..1692) because both were built from the same demos.
Overlapping ids merge two different episodes into one list, so a window straddles
the seam.

My pre-flight checked task_index, schema and frame counts -- and missed this.
The check that would have caught it is one line: are the episode_index sets
disjoint?  It is asserted at the end of this script now.

Only the episode_index column is rewritten; image blobs are copied as-is (no
decode/re-encode).  Upstream stays as symlinks, untouched.
"""
import glob, os, shutil, sys
import pyarrow as pa
import pyarrow.parquet as pq

M = "$PROJECT_ROOT/runs_flow_mjwarp/mjwarp_domain_dataset_official"
S = sorted(glob.glob("$HF_HOME/hub/datasets--physical-intelligence--libero/snapshots/*/"))[0]
OUT = "$PROJECT_ROOT/runs_flow_mjwarp/mjwarp_domain_dataset_mixed"
OFFSET = 2000                      # upstream max is 1692; 2000 clears it

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT + "/meta"); os.makedirs(OUT + "/data/mjwarp"); os.makedirs(OUT + "/data/cpu")
shutil.copy(M + "/meta/tasks.jsonl", OUT + "/meta/tasks.jsonl")

def shift(col, off):
    """episode_index may be stored as int or as a length-1 list; preserve shape."""
    if pa.types.is_list(col.type):
        return pa.array([[v[0] + off] for v in col.to_pylist()], type=col.type)
    return pa.array([v + off for v in col.to_pylist()], type=col.type)

mj_eps, n_rows = set(), 0
files = sorted(glob.glob(M + "/data/**/*.parquet", recursive=True))
for k, f in enumerate(files, 1):
    suite = os.path.basename(os.path.dirname(f))
    t = pq.read_table(f)
    i = t.schema.get_field_index("episode_index")
    t = t.set_column(i, "episode_index", shift(t.column("episode_index"), OFFSET))
    v = t.column("episode_index").to_pylist()
    mj_eps |= {x[0] if isinstance(x, list) else x for x in v}
    n_rows += len(v)
    pq.write_table(t, "%s/data/mjwarp/%s__%s" % (OUT, suite, os.path.basename(f)))
    print("  [%2d/%d] %s__%s  rows=%d" % (k, len(files), suite, os.path.basename(f), len(v)), flush=True)

up_eps, up_rows, n_up = set(), 0, 0
for f in sorted(glob.glob(S + "data/**/*.parquet", recursive=True)):
    os.symlink(f, OUT + "/data/cpu/" + os.path.basename(f))
    v = pq.read_table(f, columns=["episode_index"]).column("episode_index").to_pylist()
    up_eps |= {x[0] if isinstance(x, list) else x for x in v}
    up_rows += len(v); n_up += 1

# The check that take 1 was missing.
overlap = mj_eps & up_eps
print("\nmjwarp episode_index: %d 个, %d..%d  (%d 行)" % (len(mj_eps), min(mj_eps), max(mj_eps), n_rows))
print("cpu    episode_index: %d 个, %d..%d  (%d 行)" % (len(up_eps), min(up_eps), max(up_eps), up_rows))
assert not overlap, "episode_index still overlaps: %s" % sorted(overlap)[:10]
print("★ 无重叠，合计 %d 个 episode / %d 行 / %d 文件" % (len(mj_eps | up_eps), n_rows + up_rows, len(files) + n_up))

open(OUT + "/PROVENANCE.txt", "w").write(
    "purpose   mixed-domain co-adaptation: same states/actions, both renderers\n"
    "mjwarp    %s  (rewritten, episode_index += %d)\n"
    "cpu       %s  (symlinks, untouched)\n"
    "mix       %d mjwarp rows / %d cpu rows\n"
    "rollback  rm -rf %s   (source corpora are not modified)\n" % (M, OFFSET, S, n_rows, up_rows, OUT))
