#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/million_1218
exec >>"$d/$1.log" 2>&1
date
export FIT_THREADS=$2 SKY_DEVICE=cpu
until [ -s "$d/ready.sha256" ]; do sleep 3; done
(cd "$d" && sha256sum -c ready.sha256)
exec python -u "$d/src/fit.py" "$1"
