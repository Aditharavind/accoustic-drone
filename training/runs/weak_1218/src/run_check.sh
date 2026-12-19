#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/weak_1218
while [ ! -f "$d/config.json" ];do systemctl --user is-active --quiet skyear-fine-eval || exit 1; sleep 2; done
python -u "$d/src/live_test.py"
python "$d/src/detect.py" --session field_recordings_20261218/raw_v5_1_20261218_030736PM
python -u "$d/src/loopback.py"
