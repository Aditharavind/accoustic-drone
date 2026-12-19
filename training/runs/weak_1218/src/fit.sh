#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/weak_1218
export CUDA_VISIBLE_DEVICES=0
if ! python -u "$d/src/train.py" both --cuda >"$d/train.log" 2>&1; then
  export CUDA_VISIBLE_DEVICES=''
  python -u "$d/src/train.py" both >"$d/train_cpu.log" 2>&1
fi
