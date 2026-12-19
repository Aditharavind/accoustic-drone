#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/night_1218
exec 8>"$d/fitting.lock"
flock -n 8 || exit 0
note() {
    printf -- '- %s IST | %s\n' "$(TZ=Asia/Kolkata date '+%d %b %T')" "$*" | tee -a CONTEXT.md
}
for NIGHT_STAGE in pilot full; do
    export NIGHT_STAGE
    p=$d/$NIGHT_STAGE
    mkdir -p "$p"
    exec >>"$d/$NIGHT_STAGE.log" 2>&1
    trap 'note "Stage $NIGHT_STAGE interrupted. See runs/night_1218/$NIGHT_STAGE.log. The service will retry."' ERR
    n=32
    if [ "$NIGHT_STAGE" = full ]; then n=1024; fi
    echo "$(date) waiting for $n blocks"
    for ((i=0;i<n;i++)); do
        printf -v b '%03d' "$i"
        until [ -s "$d/blocks/$b.npz" ]; do sleep 5; done
    done
    if [ ! -s "$p/config.json" ]; then
        note "Starting $NIGHT_STAGE CPU training on $n blocks including 8 for validation. Three seeds, 24 epochs and atomic epoch checkpoints."
        python -u code/night_train.py
        note "Completed $NIGHT_STAGE fitting. See $p/training.json and tuning_validation.json. Starting matched replay."
    fi
    if [ ! -s "$p/summary.json" ]; then
        python -u code/night_evaluate.py
        note "Completed $NIGHT_STAGE comparison on field audio, environmental noise and matched synthetic ranges. See $p/summary.json."
    fi
done
