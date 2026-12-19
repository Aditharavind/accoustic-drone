#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/reject_1218
key=$1; shift
python -u "$d/src/$1.py" "${@:2}" >"$d/$key.log" 2>&1
echo PASS >>"$d/$key.log"
