#!/bin/bash
# Attribution probe for settle() cross-process reproducibility:
#   old stack, pivot floor OFF, two processes (GPU 0 / GPU 1)   -> if diag ~0.05: stack; if ~0.0004: the pivot-floor patch
#   mj313,     pivot floor OFF, two processes                    -> control, expect ~0.0004
LOG=/root/mj313/settle_attrib.log; exec > $LOG 2>&1
sed 's/"newton_pivot_floor": True/"newton_pivot_floor": False/' /root/w3_probe_reset.py > /root/w3_probe_reset_nopivot.py
grep -c '"newton_pivot_floor": False' /root/w3_probe_reset_nopivot.py
source /root/miniconda3/etc/profile.d/conda.sh
run() { # env tag gpu
  conda activate $1; export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=$3
  python /root/w3_probe_reset_nopivot.py --mode explicit --episodes 5 --suite libero_10 --task-id 1 --steps 288 --resolution 256 --output /root/w3_reset/$2.json 2>&1 | grep -E "^\[w3\]|Traceback|Error" | tail -3
  conda deactivate
}
run openvla-oft old_nopivot_A 0; run openvla-oft old_nopivot_B 1
run openvla-oft-mj313 mj313_nopivot_A 0; run openvla-oft-mj313 mj313_nopivot_B 1
conda activate openvla-oft
python - <<'PY'
import json, numpy as np
def q(t): return np.array([r["qpos"] for r in json.load(open(f"/root/w3_reset/{t}.json"))["rows"]])
for name, a, b in (("OLD stack, pivot OFF", "old_nopivot_A", "old_nopivot_B"),
                   ("mj313, pivot OFF", "mj313_nopivot_A", "mj313_nopivot_B"),
                   ("OLD stack, pivot ON (W3 probe A vs B)", "procA_gpu0", "procB_gpu1")):
    try:
        A, B = q(a), q(b)
        M = np.linalg.norm(A[:, None] - B[None], axis=2); n = len(A)
        diag = max(M[i, i] for i in range(n)); off = min(M[i, j] for i in range(n) for j in range(n) if i != j)
        print(f"{name:40s} diag max {diag:.6f}  off-diag min {off:.5f}  nearest-is-diagonal {[int(M[i].argmin()) for i in range(n)] == list(range(n))}")
    except Exception as e: print(name, "ERR", e)
PY
echo done > /root/mj313/settle_attrib.done
