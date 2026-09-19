#!/bin/bash
# What each generator's licence actually says about using its OUTPUT to train a model.
# The MiniMax H3 clause (§V.3) belongs to the video model, not to Hunyuan3D; assuming it
# carries over would be how a usable option gets discarded by mistake.
set -u
ssh -o BatchMode=yes lxc '
echo "======== Hunyuan3D 2.1 LICENSE (/root/hy3d_weights/LICENSE) ========"
ls -la /root/hy3d_weights/LICENSE
echo "--- clauses mentioning output / train / improve / model:"
grep -n -iE "output|train|improve|derivative|distill" /root/hy3d_weights/LICENSE | head -25
echo
echo "--- non-commercial wording:"
grep -n -iE "non-commercial|commercial" /root/hy3d_weights/LICENSE | head -10
echo
echo "======== TRELLIS.2 licence ========"
for f in /root/TRELLIS2/LICENSE /root/TRELLIS2/LICENSE.txt /root/TRELLIS2/LICENSE.md /root/TRELLIS2/o-voxel/LICENSE; do
  [ -f "$f" ] && echo "-- $f" && head -3 "$f"
done
echo "--- output/train clauses in TRELLIS.2 licence:"
grep -rn -iE "output|train|improve" /root/TRELLIS2/LICENSE* 2>/dev/null | head -10
'
