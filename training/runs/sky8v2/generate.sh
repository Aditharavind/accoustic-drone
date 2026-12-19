#!/bin/bash
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
exec python -u "$v/generate_v2.py" >> "$v/generation.log" 2>&1
