#!/bin/bash
# x1 env, route B: clone `appearance` (torch 2.5.1+cu121 already present) and add the rest.
source /root/miniconda3/etc/profile.d/conda.sh
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple
cd /root/x1_video
date -u +%H:%M:%SZ
conda env list | grep -q '^motionpro2 ' || conda create -y -q -n motionpro2 --clone appearance 2>&1 | tail -2
conda activate motionpro2
echo "python: $(which python)"; date -u +%H:%M:%SZ
pip install -q torchvision==0.20.1 xformers==0.0.28.post3 2>&1 | tail -3
grep -v -E "^(torch|xformers|importlib)" MotionPro/requirements.txt > /tmp/req_notorch.txt
pip install -q -r /tmp/req_notorch.txt 2>&1 | tail -5
pip install -q huggingface_hub imageio imageio-ffmpeg 2>&1 | tail -2
pip install -q -e vggt 2>&1 | tail -2
date -u +%H:%M:%SZ
python - <<'PY'
import torch, torchvision, xformers, transformers, open_clip, pytorch_lightning, timm, kornia, vggt, cv2, imageio
print("torch", torch.__version__, "tv", torchvision.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("xformers", xformers.__version__, "transformers", transformers.__version__, "pl", pytorch_lightning.__version__, "timm", timm.__version__)
PY
echo "===== INSTALL DONE ====="
