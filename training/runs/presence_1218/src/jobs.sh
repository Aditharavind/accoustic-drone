#!/bin/bash
set -eo pipefail
source runs/physics/env.sh
d=runs/presence_1218
name=$1; shift
exec >>"$d/$name.log" 2>&1
date
if [[ "$name" == "fit" ]];then export CUDA_VISIBLE_DEVICES=0;fi
export PYTHONPATH=code:$d/src
python -u "$@"
date
echo PASS
