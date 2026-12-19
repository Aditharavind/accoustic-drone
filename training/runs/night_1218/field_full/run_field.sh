#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
py="${SKYEAR_PYTHON:-$HOME/miniconda3/envs/skyear/bin/python}"
if [ ! -x "$py" ]; then py=python3; fi
exec "$py" code/field.py --device "$@"
