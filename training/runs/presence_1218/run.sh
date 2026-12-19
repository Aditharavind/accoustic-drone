#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONPATH=code PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
sha256sum --check --quiet manifest.sha256
exec python -u runs/presence_1218/src/detect.py "$@"
