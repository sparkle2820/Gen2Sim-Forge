#!/bin/bash
# Upgrade spike chain for D2. Everything happens in openvla-oft-mj313; the original env is untouched.
LOG=/root/mj313/chain.log
mkdir -p /root/mj313
exec > $LOG 2>&1
echo "=== chain start $(date -Is) ==="
for i in $(seq 1 120); do grep -q CLONE_RC /root/mj313_clone.log 2>/dev/null && break; sleep 10; done
grep CLONE_RC /root/mj313_clone.log || { echo "CLONE_TIMEOUT"; exit 2; }
grep -q "CLONE_RC=0" /root/mj313_clone.log || { echo "CLONE_FAILED"; exit 2; }

source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
echo "=== env: $CONDA_PREFIX ==="
python -c "import sys; assert 'openvla-oft-mj313' in sys.prefix, sys.prefix; print('prefix ok', sys.prefix)"

echo "=== before ==="; pip list 2>/dev/null | grep -i -E "^(mujoco|mujoco-warp|warp-lang|torch |numpy|robosuite)"
echo "=== pip install ==="
pip install --no-cache-dir "mujoco==3.13.0" "mujoco-warp==3.13.0" "warp-lang==1.17.0" 2>&1 | tail -15
echo "INSTALL_RC=${PIPESTATUS[0]}"
echo "=== after ==="; pip list 2>/dev/null | grep -i -E "^(mujoco|mujoco-warp|warp-lang|torch |numpy|robosuite|etils|absl)"
echo "=== pip check ==="; pip check 2>&1 | head -20

echo "=== import smoke ==="
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=osmesa
python - <<'PY'
import mujoco, mujoco_warp, warp as wp, torch, os
print("mujoco", mujoco.__version__, "| mujoco_warp", getattr(mujoco_warp, "__version__", "?"), "| warp", wp.__version__, "| torch", torch.__version__)
wp.init()
print("warp devices", [str(d) for d in wp.get_devices()])
p = os.path.dirname(mujoco_warp.__file__)
import subprocess
n = subprocess.run(["grep", "-rl", "ray_splat", p], capture_output=True, text=True).stdout.strip().splitlines()
print("ray_splat files:", n)
import robosuite; print("robosuite", robosuite.__version__)
from libero.libero import benchmark; print("libero import ok")
PY
echo "SMOKE_RC=$?"

echo "=== original env untouched? ==="
conda activate openvla-oft
pip list 2>/dev/null | grep -i -E "^(mujoco|mujoco-warp|warp-lang)"
conda deactivate

echo "=== env suite on mj313 (GPU 1) $(date -Is) ==="
bash /root/run_env_suite.sh openvla-oft-mj313 mj313 1
tail -5 /root/mj313/suite_mj313.log

echo "=== W3 native 5-episode smoke on mj313 (GPU 1) $(date -Is) ==="
bash /root/run_w3_loop_env.sh native 5 288 native5_mj313 1 openvla-oft-mj313 > /root/mj313/w3_native5_mj313.log 2>&1
echo "W3_SMOKE_RC=$?"
grep -E "^\[w3\]" /root/mj313/w3_native5_mj313.log | tail -12
echo "=== chain done $(date -Is) ==="
