#!/bin/bash
source "$(dirname "$0")/env.sh"
exec >> "$v/training.log" 2>&1
echo "$(date -Iseconds) waiting for verified shards"
while [[ ! -f "$v/scenes/COMPLETE" ]]; do sleep 5;done
echo "$(date -Iseconds) fitting"
python -u "$v/train_whine.py"
echo "$(date -Iseconds) finished"
