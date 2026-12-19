#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/temporal_1218
exec >>$d/check.log 2>&1
until test -s "$d/config.json"; do sleep 2; done
until test -s "$d/no_context/config.json"; do sleep 2; done
date
python -u "$d/src/sequence_test.py"
python -u "$d/src/compare.py" >$d/compare.log 2>&1 &
compare=$!
python -u "$d/src/live_test.py"
python -u "$d/src/detect.py" --windows --session field_recordings_20261218/raw_v5_1_20261218_030736PM >$d/replay.jsonl
wait $compare
date
