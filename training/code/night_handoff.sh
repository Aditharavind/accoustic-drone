#!/bin/bash
set -eu
source runs/physics/env.sh
exec python -u code/night_handoff.py >>runs/night_1218/handoff.log 2>&1
