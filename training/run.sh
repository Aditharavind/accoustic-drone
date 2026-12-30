#!/usr/bin/env bash
# Operations run within training/. Use a dedicated working copy for fitting.
set -eu
cd "$(dirname "$0")"
source runs/sky8v2/env.sh
case "${1:-help}" in
  whine) python "$v/full_audit.py"; python -u "$v/train_motor.py" ;;
  hybrid) python -u "$v/train_hybrid.py"; python -u "$v/refine.py" ;;
  compact) python runs/million_1218/src/fit.py mlp; python runs/million_1218/src/fit.py transformer ;;
  generate) for script in generate_v2 generate_hard generate_motor full_audit; do python -u "$v/$script.py";done ;;
  bpf-scenes) python -u "$v/bpf_render.py"; python -u "$v/bpf_extract.py" ;;
  bpf) python -u "$v/train_bpf.py" ;;
  field-scenes) python -u "$v/field_scenes.py" ;;
  field) python -u "$v/train_field.py"; python -u "$v/blend_field.py" ;;
  sequences) python -u "$v/generate_hybrid.py" ;;
  *) echo 'Usage: bash run.sh {whine|hybrid|compact|generate|sequences|field-scenes|field|bpf-scenes|bpf}'; exit 2 ;;
esac
