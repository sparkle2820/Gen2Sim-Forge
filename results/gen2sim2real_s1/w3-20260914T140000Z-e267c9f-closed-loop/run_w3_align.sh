#!/bin/bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate appearance
export CUDA_VISIBLE_DEVICES=1
python /root/w3_probe_align.py 2>&1 | grep -v 'No CUDA toolkit'
