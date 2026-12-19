#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/traffic_1218
exec >>$d/train.log 2>&1
for i in {1..150}; do
  if [ "$(find $d/blocks -name '*.npz' | wc -l)" = 88 ];then
     python -u $d/src/train_road.py
     exit 0
  fi
  sleep 4
done
exit 1
