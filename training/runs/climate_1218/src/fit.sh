#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/climate_1218
exec >>$d/train.log 2>&1
for i in {1..300}; do
  if [ "$(find $d/blocks -name '*.npz' | wc -l)" = 132 ];then
     python -u $d/src/train_climate.py
     exit 0
  fi
  sleep 3
done
exit 1
