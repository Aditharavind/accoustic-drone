#!/bin/bash
source "$(dirname "$0")/env.sh"
exec >> "$v/training_b.log" 2>&1
echo "$(date -Iseconds) waiting for verified shards"
while [[ ! -f "$v/hard/COMPLETE" ]]; do sleep 5;done
echo "$(date -Iseconds) fitting"
python -u "$v/train_robust.py"
python -u "$v/field_b.py" > "$v/field_b.log" 2>&1
echo "$(date -Iseconds) finished"
