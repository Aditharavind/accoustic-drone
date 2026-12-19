#!/bin/bash
set -eu
source runs/physics/env.sh
export MIX_WORKERS=18
exec >>runs/night_1218/generation.log 2>&1
date
exec python -u code/night_mix.py
