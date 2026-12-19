#!/bin/bash
set -eu
source runs/physics/env.sh
export NIGHT_STAGE=mixed
d=runs/night_1218
p="$d/mixed"
mkdir -p "$p"
exec >>"$d/mixed.log" 2>&1
if [ ! -s "$p/config.json" ]; then python -u code/device_mix_train.py; fi
if [ ! -s "$p/summary.json" ]; then python -u code/night_evaluate.py; fi
python -u code/device_mix_export.py
