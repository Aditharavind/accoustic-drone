#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/temporal_1218
exec >>$d/control.log 2>&1
date
until [ "$(find "$d/blocks" -name '*.npz'|wc -l)" = 200 ]; do sleep 3; done
(cd runs/million_1218 && sha256sum -c ready.sha256)
exec python -u "$d/src/train.py" --no-context
