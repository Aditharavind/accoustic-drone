#!/usr/bin/env bash
# v4 pipeline (CONTEXT.md section 11 F). Fixes: realistic 128-mic rendering + distance mixture (A1), robust comb
# score + WIDE tree bands (A2), ESC-50 noise symmetric on both classes, directional/diffuse, fold 5 held out (B),
# OHEM + Pd-aware checkpoint score (D1), cross-array f0 consensus in infer (D2). v2/v3 artifacts are never touched:
# everything writes to runs/*_v4* and reports/*_v4*.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TRAIN_THREADS=6
NB=data_noise/esc50/noise_bank.npz
V4="--feat wide --render v4 --noise $NB --ohem 1.0"
V3="--feat wide_v3 --render v3"
log() { echo "[$(date '+%F %I:%M %p')] $*"; }
fold_of() { case $1 in p2c*) echo phantom_to_chinese;; c2p*) echo chinese_to_phantom;; s2r*) echo synth_to_real;; *) echo all;; esac; }
mfield() { $PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(m['eval']['model_fused_3arrays'][sys.argv[2]])" "$@" 2>/dev/null || echo nan; }

[ -f $NB ] || { log "noise bank missing: $NB"; exit 1; }
$PY code/tests/test_core.py > runs/tests_v4.log 2>&1 && log "unit tests passed" || { log "UNIT TESTS FAILED (runs/tests_v4.log)"; exit 1; }

log "phase A4: generalisation proof (3 wide CNN runs) || trees + size classifier"
for spec in s2r_v4_s0:1.0 p2c_v4_s0:0.5 c2p_v4_s0:0.5; do
  n=${spec%%:*}; sy=${spec##*:}; mkdir -p runs/$n
  $PY code/train.py --cache features/cache --fold $(fold_of $n) --val 1 --val_every 1000 --patience 3 \
      --steps 8000 --synth $sy $V4 --out runs/$n > runs/$n/train.log 2>&1 &
  sleep 90
done
( for spec in tree_s2r_v4:1.0 tree_p2c_v4:0.5 tree_c2p_v4:0.5; do
    n=${spec%%:*}; sy=${spec##*:}; f=${n#tree_}; mkdir -p runs/$n
    $PY code/tree_head.py --cache features/cache --fold $(fold_of $f) --synth $sy $V4 --out runs/$n > runs/$n/train.log 2>&1
  done
  mkdir -p runs/size_class_v4
  $PY code/size_class.py --cache features/cache --public data_public --noise $NB --out runs/size_class_v4 \
      > runs/size_class_v4/train.log 2>&1 ) &
wait
for n in s2r p2c c2p; do
  [ -f runs/tree_${n}_v4/tree.pkl ] && [ -f runs/${n}_v4_s0/model.pt ] || continue
  mkdir -p runs/tree_${n}_v4_fuse
  $PY code/tree_head.py --cache features/cache --fold $(fold_of $n) --load_tree runs/tree_${n}_v4/tree.pkl \
      --cnn runs/${n}_v4_s0/model.pt --out runs/tree_${n}_v4_fuse > runs/tree_${n}_v4_fuse/train.log 2>&1
done
log "phase A4 done"

# ---- quality gate (CONTEXT.md 11 F step 4) ----
S2R=$(mfield runs/s2r_v4_s0/metrics.json auc)
P4=$(mfield runs/p2c_v4_s0/metrics.json pd_at_fpr1pct); C4=$(mfield runs/c2p_v4_s0/metrics.json pd_at_fpr1pct)
P3=$(mfield runs/p2c_syn_s0/metrics.json pd_at_fpr1pct); C3=$(mfield runs/c2p_syn_s0/metrics.json pd_at_fpr1pct)
CHOICE=$($PY - "$S2R" "$P4" "$C4" "$P3" "$C3" 2> runs/gate_v4.txt <<'EOF'
import math, sys
s2r, p4, c4, p3, c3 = (float(v) for v in sys.argv[1:])
v4 = (p4 + c4) / 2
v3 = (p3 + c3) / 2
ok_s2r = s2r >= 0.88
ok_real = (not math.isnan(v4)) and (math.isnan(v3) or v4 >= v3 - 0.02)
print("v4" if ok_real else "v3")
sys.stderr.write(f"GATE (PROVISIONAL, CONTEXT.md 12: review each direction; the fold test sessions that chose the "
                 f"config must not also be the final performance claim)\n"
                 f"  s2r_v4 real AUC {s2r:.3f} (target >=0.88: {'PASS' if ok_s2r else 'FAIL'}, logged only)\n"
                 f"  phantom->chinese Pd@1%: v4 {p4:.3f} vs v3 {p3:.3f}\n"
                 f"  chinese->phantom Pd@1%: v4 {c4:.3f} vs v3 {c3:.3f}\n"
                 f"  mean v4 {v4:.3f} vs v3 {v3:.3f} -> {'v4' if ok_real else 'v3'} (2 pt tolerance)\n")
EOF
)
log "$(cat runs/gate_v4.txt)"
log "final configuration chosen by the gate: $CHOICE"
echo "$CHOICE" > runs/final_config_v4.txt
if [ "$CHOICE" = v4 ]; then CFG="$V4"; else CFG="$V3"; fi

N=$($PY - <<'EOF'
import json, os
s = [json.load(open(f"runs/{n}/metrics.json")).get("best_step", 6000) for n in ("p2c_v4_s0", "c2p_v4_s0")
     if os.path.exists(f"runs/{n}/metrics.json")]
print(min(8000, max(5000, int(round(sum(s) / max(len(s), 1) / 1000.0)) * 1000)) if s else 6000)
EOF
)
log "phase B4: final demo ensemble ($CHOICE config), $N steps, 3 seeds || tree_all_v4"
for s in 0 1 2; do
  mkdir -p runs/all_v4_s$s
  $PY code/train.py --cache features/cache --fold all --seed $s --steps $N --synth 0.5 $CFG \
      --out runs/all_v4_s$s > runs/all_v4_s$s/train.log 2>&1 &
  sleep 90
done
( mkdir -p runs/tree_all_v4
  $PY code/tree_head.py --cache features/cache --fold all --synth 0.5 $CFG --out runs/tree_all_v4 \
      > runs/tree_all_v4/train.log 2>&1 ) &
wait
log "phase B4 done"

log "phase C4: verification benchmarks"
FINAL="runs/all_v4_s0/model.pt runs/all_v4_s1/model.pt runs/all_v4_s2/model.pt"
TREE=runs/tree_all_v4/tree.pkl
# (4) end-to-end demo smoke test: calibrate -> drone (must alarm) / background (0 false alarms); raw + hardened
$PY code/infer.py --model $FINAL --tree $TREE --session data/20261207_line/background/0003_bg_Outdoor_175914 \
    --calibrate reports/site_thr_v4.json > runs/calibrate_v4.log 2>&1
for mode in 0 1; do
  sfx=$([ $mode = 1 ] && echo _hardened || echo "")
  $PY code/infer.py --model $FINAL --tree $TREE --f0_consensus $mode --session data/20261207_line/drone/0004_drone_181344 \
      --thr_file reports/site_thr_v4.json > reports/demo_v4_drone_0004$sfx.jsonl 2>> runs/infer_v4.err
  $PY code/infer.py --model $FINAL --tree $TREE --f0_consensus $mode --session data/20261207_line/background/0004_bg_Outdoor_181010 \
      --thr_file reports/site_thr_v4.json > reports/demo_v4_bg_0004$sfx.jsonl 2>> runs/infer_v4.err
done
$PY code/count_eval.py --cache features/cache --out reports/counting_v4.json > runs/counting_v4.log 2>&1
# (2)+(3) public unseen real drones + held-out ESC-50 fold-5 false alarms; each model on ITS fold's unseen background
for spec in "v2:runs/p2c_long_s0/model.pt:runs/tree_p2c/tree.pkl:phantom_to_chinese" \
            "v3:runs/p2c_syn_s0/model.pt:runs/tree_p2c_syn/tree.pkl:phantom_to_chinese" \
            "v4:runs/p2c_v4_s0/model.pt:runs/tree_p2c_v4/tree.pkl:phantom_to_chinese" \
            "s2r_v3:runs/s2r_s0/model.pt:runs/tree_s2r/tree.pkl:synth_to_real" \
            "s2r_v4:runs/s2r_v4_s0/model.pt:runs/tree_s2r_v4/tree.pkl:synth_to_real"; do
  IFS=: read -r name mod tr fold <<< "$spec"
  [ -f "$mod" ] || continue
  $PY code/eval_public.py --cache features/cache --public data_public --model $mod --tree $tr --confusers $NB \
      --fold $fold --snr 10,0,-10,-15 --out reports/public_unseen_$name.json > runs/public_$name.log 2>&1
done
$PY code/make_report.py . > /dev/null
log "done -> reports/RESULTS.md"
