"""Per-task paired comparison: domain-post-trained TurboVLA vs the released weights.

Both runs use the official evaluator, official protocol, seed 7, 50 trials/task --
so the initial-state sequences match and the comparison is paired per task.

The log's `running=` counter is CUMULATIVE across tasks, not per-task; per-task
counts are recovered by differencing at task boundaries.  Reading it as per-task
is how the earlier monitor stopped reporting after task 0.
"""
import os, tempfile
import re, sys

LOG = os.path.join(os.environ.get("TMP", tempfile.gettempdir()),
                   "turbovla_ft_cpu", "run.log")
# released TurboVLA libero_spatial, from the reproduction gate (docs/08)
BASE = {0: 50, 1: 50, 2: 50, 3: 49, 4: 49, 5: 10, 6: 50, 7: 50, 8: 47, 9: 49}

rows = {}
prev_cum = 0
for m in re.finditer(r"task=(\d+) episode=49 success=\w+ running=(\d+)/(\d+)", open(LOG).read()):
    t, cum, tot = int(m.group(1)), int(m.group(2)), int(m.group(3))
    rows[t] = cum - prev_cum
    prev_cum = cum

if not rows:
    sys.exit("no completed tasks yet")

print("%-6s %10s %12s %8s" % ("task", "released", "domain-FT", "delta"))
print("-" * 40)
sb = sf = 0
for t in sorted(rows):
    b, f = BASE[t], rows[t]
    sb += b; sf += f
    flag = "  <- 环境问题任务(docs/08 2.1)" if t == 5 else ""
    print("%-6d %8d/50 %10d/50 %+8d%s" % (t, b, f, f - b, flag))
print("-" * 40)
n = len(rows) * 50
print("小计   %8d/%d = %.1f%%   %6d/%d = %.1f%%   %+.1f pp"
      % (sb, n, 100*sb/n, sf, n, 100*sf/n, 100*(sf-sb)/n))
if len(rows) < 10:
    print("\n(仅 %d/10 个任务完成，未跑完)" % len(rows))
else:
    # t5 is an environment defect, not a policy signal -- report both ways
    sb5 = sb - BASE[5]; sf5 = sf - rows[5]
    print("剔除 t5 %6d/450 = %.1f%%   %6d/450 = %.1f%%   %+.1f pp"
          % (sb5, 100*sb5/450, sf5, 100*sf5/450, 100*(sf5-sb5)/450))
