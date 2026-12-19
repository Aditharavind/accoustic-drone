#!/bin/bash
set -eu
source runs/physics/env.sh
d=runs/night_1218
exec >>"$d/package.log" 2>&1
for NIGHT_STAGE in pilot full; do
    export NIGHT_STAGE
    p=$d/$NIGHT_STAGE
    if [ -s "$p/SHA256SUMS" ] && (cd "$p" && sha256sum -c SHA256SUMS); then continue; fi
    until grep -q "Completed $NIGHT_STAGE comparison" "$d/$NIGHT_STAGE.log" 2>/dev/null; do sleep 5; done
    echo "$(date) exporting $NIGHT_STAGE"
    python -u code/night_export.py
done
