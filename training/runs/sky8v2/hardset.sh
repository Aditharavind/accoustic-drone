#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
exec python -u "$v/generate_hard.py" >> "$v/hardset.log" 2>&1
