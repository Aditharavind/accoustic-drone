#!/bin/bash
set -eu
d=runs/night_1218/recovery_s2
m=(runs/all_v5_s0/model.pt runs/all_v5_s1/model.pt "$d/model.pt")
python code/infer.py --model "${m[@]}" --session data/20261207_line/background/0003_bg_Outdoor_175914 --calibrate "$d/threshold.json"
python code/eval_1217.py --test_cache features/cache_1217_test --cal_cache features/cache_1217_train --out "$d/comparison.json" --det \
 v3_final=runs/all_v4_s0/model.pt,runs/all_v4_s1/model.pt,runs/all_v4_s2/model.pt@export_hf/thr_v3_final.json \
 v5_recovery="${m[0]},${m[1]},${m[2]}@$d/threshold.json"
