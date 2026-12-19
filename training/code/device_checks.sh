#!/bin/bash
set -eu
for stage in reference mixed full; do
    log="runs/night_1218/stream_$stage.log"
    if ! bash code/device_check.sh "$stage" >"$log" 2>&1; then
        printf -- '- %s IST | Recorded UDP check failed for %s. See %s before use.\n' "$(date '+%d %b %T')" "$stage" "$log" >>CONTEXT.md
    fi
done
