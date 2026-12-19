#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/change_1218
while systemctl --user is-active --quiet skyear-change-train; do sleep 2; done
test -e "$d/config.json"
if [ "$1" = live ];then
  python -u "$d/src/live_test.py"
  python "$d/src/detect.py" --session field_recordings_20261218/raw_v5_1_20261218_030736PM
  python -u "$d/src/loopback.py"
else
  python -u "$d/src/evaluate.py"
fi
