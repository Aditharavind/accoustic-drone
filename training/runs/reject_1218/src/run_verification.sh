#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/reject_1218
wait_for_job() {
    while systemctl --user is-active --quiet "skyear-reject-$1"; do sleep 2; done
    grep -q '^PASS$' "$d/$2.log"
}
wait_for_job verifier fitseq
/bin/bash "$d/src/jobs.sh" choose seq_eval calibrate
echo "Thresholds fixed"
pids=()
for spec in 'seqactual seq_eval recorded field' 'seqroad seq_eval road entry' 'seqmore seq_eval pure challenge far esc' 'sequnseen seq_eval unseen' 'seqlive seq_test'; do
    /bin/bash "$d/src/jobs.sh" $spec &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
