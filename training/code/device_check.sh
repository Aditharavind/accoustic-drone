#!/bin/bash
set -eu
source runs/physics/env.sh
base=$PWD
d=$PWD/runs/night_1218
stage=$1
case "$stage" in
reference) zip=$PWD/runs/physics/SkyEar-ensemble.zip; config=runs/physics/config.json;;
mixed|full) until [ -s "$d/$stage/SHA256SUMS" ]; do sleep 15; done; (cd "$d/$stage"; sha256sum -c SHA256SUMS); zip=$d/$stage/SkyEar-tuned.zip; config=runs/night_1218/$stage/config.json;;
*) exit 2;;
esac
kit="$d/field_$stage"
mkdir -p "$kit"
python -m zipfile -e "$zip" "$kit"
cp -r "$d/device_tools/." "$kit"
cd "$kit"
data="$base/data_new/20261217/drone data 17-12-2026/data"
python -u check_stream.py --background "$data"/R001* --flight "$data"/R008* --config "$config"
printf -- '- %s IST | %s package passed the recorded R001 and R008 UDP checks, including BLIND after input stopped. See runs/night_1218/field_%s/stream_results.json for timing and packet loss.\n' "$(date '+%d %b %T')" "$stage" "$stage" >>"$base/CONTEXT.md"
