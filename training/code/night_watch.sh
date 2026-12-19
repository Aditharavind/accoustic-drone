#!/bin/bash
set -eu
source runs/physics/env.sh
export CUDA_VISIBLE_DEVICES=0
exec python -u code/night_watch.py >>runs/night_1218/monitor.log 2>&1
