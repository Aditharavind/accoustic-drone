#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
unset PYTHONHOME PYTHONPATH
export GRADIO_ANALYTICS_ENABLED=False PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export PYTHONNOUSERSITE=1 SKYEAR_NO_BROWSER=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export MPLCONFIGDIR="$PWD/settings/matplotlib" PORT="${PORT:-7864}"
if [[ -f runtime/arch ]]; then
    arch=$(cat runtime/arch)
    if [[ "$arch" != "$(uname -m)" ]];then
        echo "This package requires $arch. Current machine is $(uname -m)." >&2
        exit 1
    fi
    py="$PWD/runtime/python/bin/python3"
    if [[ ! -x "$py" ]];then echo "Extract the full archive on a Linux filesystem." >&2; exit 1; fi
else
    py="${SKYEAR_PYTHON:-python3}"
fi
exec "$py" -IBu launch_local.py "$@"
