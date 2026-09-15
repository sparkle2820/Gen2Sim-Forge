#!/bin/bash
# $1 conda env, $2 tag, $3 gpu. Runs the pipeline/env suite and writes a log + junit xml.
ENV=${1:-openvla-oft}; TAG=${2:-$ENV}; GPU=${3:-0}
source /root/miniconda3/etc/profile.d/conda.sh
conda activate $ENV
export LIBERO_ROOT=/root/openvla-oft/LIBERO MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p /root/mj313
cd /root/ConvexWarp-MJ
python -c "import mujoco, mujoco_warp, warp; print('STACK', mujoco.__version__, getattr(mujoco_warp,'__version__','?'), warp.__version__)" > /root/mj313/suite_$TAG.log 2>&1
python -m pytest -q -rs --no-header -p no:cacheprovider \
  --junitxml=/root/mj313/suite_$TAG.xml \
  pipeline/env >> /root/mj313/suite_$TAG.log 2>&1
echo "SUITE_RC=$?" >> /root/mj313/suite_$TAG.log
