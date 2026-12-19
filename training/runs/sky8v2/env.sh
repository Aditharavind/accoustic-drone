set -eu
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$v/../.."
export PYTHONPATH="$v:$PWD/runs/presence_1218/src:$PWD/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
