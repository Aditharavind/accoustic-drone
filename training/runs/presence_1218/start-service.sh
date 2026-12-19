#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PATH="$PATH"
sha256sum -c SkyEar-presence.zip.sha256
cd release
sha256sum --check --quiet manifest.sha256
exec systemd-run --user --unit=skyear-presence-preview --working-directory="$PWD" \
    -p Restart=on-failure -p RestartSec=4s -p WatchdogSec=15s -p Type=notify \
    -p TimeoutStartSec=80s -p NoNewPrivileges=true -p UMask=0077 -p LimitCORE=0 \
    --setenv=PATH="$PATH" /bin/bash "$PWD/run.sh" --live --profile baseline \
    --bind 127.0.0.1 --port 43888 --ips A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9 \
    --dashboard-port 8765 --log-dir "$PWD/../runtime" --quiet
