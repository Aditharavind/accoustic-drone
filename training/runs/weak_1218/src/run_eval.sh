#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/weak_1218
while systemctl --user is-active --quiet skyear-fine-train; do sleep 3; done
python -c "import json; assert all(len(json.load(open('runs/weak_1218/'+k+'.json')))==14 for k in ('spectral','harmonic'))"
python -u "$d/src/experiment.py"
