#!/bin/bash
set -eu
source runs/physics/env.sh
export NIGHT_STAGE=mid
d=runs/night_1218
p="$d/mid"
mkdir -p "$p"
exec >>"$d/mid.log" 2>&1
if [ ! -s "$p/config.json" ]; then python -u code/night_train.py; fi
if [ ! -s "$p/summary.json" ]; then python -u code/night_evaluate.py; fi
python -u code/night_export.py
