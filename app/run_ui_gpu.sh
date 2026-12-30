#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
unset PYTHONHOME PYTHONPATH
export GRADIO_ANALYTICS_ENABLED=False PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
export SKYEAR_NO_BROWSER=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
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

py="${SKYEAR_PYTHON:-python3}"
echo "Launching SkyEar 9 on GPU with $py..."
"$py" -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
exec "$py" -Bu launch_local.py "$@"
