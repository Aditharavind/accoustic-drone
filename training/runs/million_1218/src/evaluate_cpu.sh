#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/million_1218
exec >>$d/evaluate.log 2>&1
for m in plain mlp transformer; do until test -s "$d/$m/config.json"; do sleep 3; done; done
date
python -u $d/src/validate.py
python -u $d/src/evaluate.py
python -u $d/src/speed.py
