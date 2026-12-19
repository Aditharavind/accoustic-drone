#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/reject_1218
for i in {1..600}; do
    if test -f "$d/sequence.json"; then break; fi
    sleep 1
done
test -f "$d/sequence.json"
/bin/bash "$d/src/jobs.sh" parity parity &
a=$!
/bin/bash "$d/src/jobs.sh" sequdp loopback sequence &
b=$!
for i in {1..300}; do
    if test -s "$d/seq_field_comparison.csv"; then break; fi
    sleep 1
done
/bin/bash "$d/src/jobs.sh" audit audit
wait "$a"
wait "$b"
