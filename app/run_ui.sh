#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
unset PYTHONHOME PYTHONPATH
export GRADIO_ANALYTICS_ENABLED=False PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
if [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]]; then
    export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
else
    export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
fi
export PYTHONNOUSERSITE=1 SKYEAR_NO_BROWSER=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export MPLCONFIGDIR="$PWD/settings/matplotlib" PORT="${PORT:-7864}" UDP_PORT="${UDP_PORT:-8088}"

# Stop any previous SkyEar UI, worker, or process holding the UDP/HTTP ports.
stop_port() {
    local proto="$1" port="$2" pids=""
    if command -v fuser >/dev/null 2>&1; then
        pids=$(fuser "${port}/${proto}" 2>/dev/null || true)
    elif command -v ss >/dev/null 2>&1; then
        local flag="-ulnp"
        [[ "$proto" == "tcp" ]] && flag="-tlnp"
        pids=$(ss "$flag" "sport = :${port}" 2>/dev/null | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | sort -u)
    fi
    for pid in $pids; do
        [[ -n "$pid" && "$pid" != "$$" ]] && kill -TERM "$pid" 2>/dev/null || true
    done
    if [[ -n "$pids" ]]; then
        sleep 0.5
        for pid in $pids; do
            [[ -n "$pid" && "$pid" != "$$" ]] && kill -KILL "$pid" 2>/dev/null || true
        done
    fi
}
stop_port udp "$UDP_PORT"
stop_port tcp "$PORT"
pkill -f "launch_local\.py|presence_worker\.py" 2>/dev/null || true
sleep 0.3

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
