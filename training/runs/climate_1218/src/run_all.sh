#!/bin/bash
# Run from ~/Desktop/R/drone. Completed files and training checkpoints are reused.
set -eu
source runs/physics/env.sh
d=runs/climate_1218
python -W error::RuntimeWarning -u "$d/src/climate_mix.py"
python -u "$d/src/verify_climate.py"
python -u "$d/src/train_climate.py"
python -u "$d/src/climate_test.py"
python -u "$d/src/compare_weather.py"
python -u "$d/src/eval_legacy.py"
python -u "$d/src/demo.py"

python -u "$d/src/joint_weather.py"
python -u "$d/src/joint_legacy.py"
