"""Per-task expert demo stats for libero_10, using LIBERO's own task->demo mapping."""
import os, json
import h5py
from libero.libero import benchmark, get_libero_path

bench = benchmark.get_benchmark_dict()["libero_10"]()
out = []
for tid in range(bench.n_tasks):
    task = bench.get_task(tid)
    rec = {"task_id": tid, "language": task.language}
    try:
        rel = bench.get_task_demonstration(tid)
        path = os.path.join(get_libero_path("datasets"), *rel.split("/"))
        with h5py.File(path, "r") as fh:
            lens = sorted(fh["data"][k]["actions"].shape[0] for k in fh["data"])
        p90 = int(lens[min(len(lens) - 1, int(0.9 * len(lens)))])
        rec.update(n=len(lens), median=int(lens[len(lens) // 2]), p90=p90, max=int(lens[-1]),
                   cap=int(-(-p90 // 8) * 8))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    out.append(rec)
print(json.dumps(out, ensure_ascii=False))
