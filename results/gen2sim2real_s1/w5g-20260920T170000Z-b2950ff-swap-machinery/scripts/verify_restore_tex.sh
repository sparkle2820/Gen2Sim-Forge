#!/bin/bash
# 验证补丁：故意改一张贴图，跑 restore，确认被复原。
set -u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate openvla-oft-mj313
T=/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/milk/texture_map.png
python - <<'PY'
from PIL import Image
T = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/milk/texture_map.png"
im = Image.open(T); im.rotate(90, expand=True).save(T)
print("已故意旋转 milk 贴图")
PY
python /root/libero_swap.py restore
python - <<'PY'
import sys; sys.path.insert(0, "/root")
T = "/root/openvla-oft/LIBERO/libero/libero/assets/stable_hope_objects/milk/texture_map.png"
B = "/root/libero_asset_backup/stable_hope_objects/milk/texture_map.png"
same = open(T,"rb").read() == open(B,"rb").read()
print("restore 后与备份逐字节一致:", same)
raise SystemExit(0 if same else 1)
PY
