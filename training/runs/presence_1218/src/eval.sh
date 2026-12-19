#!/bin/bash
set -eu
d=runs/presence_1218
while systemctl --user is-active --quiet skyear-presence-cal;do sleep 2;done
test -s "$d/settings.json"
ids=()
for arg in "real real field" "legacy road unseen finalroad" "other far entry esc challenge";do
    id=${arg%% *}
    bash "$d/src/jobs.sh" "$id" "$d/src/verify.py" ${arg#* } &
    ids+=($!)
done
while systemctl --user is-active --quiet skyear-presence-fresh;do sleep 2;done
bash "$d/src/jobs.sh" scoring "$d/src/verify.py" fresh &
ids+=($!)
error=0; for p in "${ids[@]}"; do wait "$p" || error=1; done; exit "$error"
