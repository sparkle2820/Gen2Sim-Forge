"""GPU 侧奖励谓词覆盖率：在线 RL 的真正卡点在这里，不在策略头。

在线 RL 每个 env step 都要奖励。若奖励只能由 CPU MuJoCo 的 _check_success 给出，
384 路 GPU rollout 就会被 CPU 判定卡住 —— MJWarp 的吞吐优势被吃掉。
所以先量清楚：resolve_libero_goal 到底能覆盖 40 个任务里的几个。
"""
import os, sys, json, collections
sys.path.insert(0, "$PROJECT_ROOT/scripts")
sys.path.insert(0, "$PROJECT_ROOT/LIBERO")
os.environ.setdefault("MUJOCO_GL", "osmesa")
from warp_libero_reward import resolve_libero_goal
import mujoco
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
bm = benchmark.get_benchmark_dict()
rows, pred_counter, unsup_counter = [], collections.Counter(), collections.Counter()
printed_one = False

for suite in SUITES:
    ts = bm[suite]()
    for tid in range(10):
        task = ts.get_task(tid)
        xml = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        try:
            env = OffScreenRenderEnv(bddl_file_name=xml, camera_heights=64, camera_widths=64)
            mjm = env.env.sim.model._model
            specs, lang = resolve_libero_goal(mjm, suite, tid, success_xy_tol=0.03)
            env.close()
        except Exception as e:
            rows.append((suite, tid, "ERROR", str(e)[:70], "")); continue
        sup = [s for s in specs if not s.get("unsupported")]
        uns = [" ".join(map(str, s["raw"])) if isinstance(s.get("raw"), (list, tuple)) else str(s.get("raw", "?"))
               for s in specs if s.get("unsupported")]
        for s in specs:
            raw = s.get("raw", "?")
            if isinstance(raw, (list, tuple)):
                head = str(raw[0]) if raw else "?"
                raw = " ".join(map(str, raw))
            else:
                head = (str(raw).strip("() ").split() or ["?"])[0]
            pred_counter[head] += 1
            if s.get("unsupported"): unsup_counter[head] += 1
        if not printed_one and specs:
            print("### spec 结构样例:", json.dumps(specs[0], default=str)[:300]); printed_one = True
        rows.append((suite, tid, "FULL" if not uns else ("PARTIAL" if sup else "NONE"),
                     ";".join(uns)[:70], str(len(specs))))

print("%-16s %3s %-8s %-4s %s" % ("suite", "tid", "coverage", "n", "unsupported"))
print("-" * 96)
for r in rows: print("%-16s %3s %-8s %-4s %s" % (r[0], r[1], r[2], r[4], r[3]))
c = collections.Counter(r[2] for r in rows)
print("-" * 96)
print("覆盖:", dict(c), " 共", len(rows), "个任务")
print("谓词出现次数:", dict(pred_counter))
print("其中不支持:", dict(unsup_counter))
json.dump({"rows": rows, "pred": dict(pred_counter), "unsup": dict(unsup_counter)},
          open("$TMP/pred_coverage.json", "w"), indent=1)
