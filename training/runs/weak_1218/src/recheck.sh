#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/weak_1218
FROZEN_PRED=1 python -u "$d/src/experiment.py" >"$d/final.log" 2>&1
python -u "$d/src/compare_field.py" >"$d/compare.log" 2>&1
python -u "$d/src/audit.py" >"$d/audit.log" 2>&1
bash "$d/src/run_check.sh" >"$d/check.log" 2>&1
