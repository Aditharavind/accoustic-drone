#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/weak_1218
python -u "$d/src/field.py"
python -u "$d/src/gap.py"
while [ ! -f "$d/config.json" ];do systemctl --user is-active --quiet skyear-fine-eval || exit 1; sleep 3; done
python -u "$d/src/compare_field.py"
