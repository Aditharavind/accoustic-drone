#!/bin/bash
source "$(dirname "$0")/env.sh"
exec >> "$v/motor.log" 2>&1
echo "$(date -Iseconds) generating"
CUDA_VISIBLE_DEVICES='' python -u "$v/generate_motor.py"
echo "$(date -Iseconds) fitting"
python -u "$v/train_motor.py"
python -u "$v/field_c.py" > "$v/field_c.log" 2>&1
echo "$(date -Iseconds) finished"
