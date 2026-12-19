set -eu
source "$(dirname "$0")/env.sh"
python -Bu "$v/evaluate_hybrid.py" >"$v/hybrid/field.log" 2>&1
until test -f "$v/hybrid/complete.json";do sleep 4;done
python -Bu "$v/train_hybrid.py" >"$v/hybrid/fit.log" 2>&1
python -Bu "$v/compare_field.py" >>"$v/hybrid/field.log" 2>&1
