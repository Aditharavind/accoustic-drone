#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/climate_1218
exec >>$d/eval.log 2>&1
for i in {1..300}; do
    if [ -s "$d/config.json" ]; then
        if [ ! -s "$d/legacy_results.json" ]; then python -u $d/src/eval_legacy.py; fi
        if [ "$(find $d/heldout -name '*.npz' | wc -l)" = 168 ]; then
            python -u $d/src/compare_weather.py
            exit 0
        fi
    fi
    sleep 3
done
exit 1
