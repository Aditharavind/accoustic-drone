#!/usr/bin/env bash
# v3 pipeline: market-wide detector. Synthetic market drones (skyear/synth.py: FPV, cinewhoop, mini, prosumer,
# enterprise, agri hexa/octo, heavy octo, fixed-wing/VTOL) mixed into REAL site background + real recorded drones,
# WIDE features (f0 22-1500 Hz, band 20-7000 Hz). Validation-based early stopping, trees, fusion, final ensemble.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
MAXSTEPS=${MAXSTEPS:-10000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TRAIN_THREADS=6
log() { echo "[$(date '+%F %I:%M %p')] $*"; }
fold_of() { case $1 in p2c*) echo phantom_to_chinese;; c2p*) echo chinese_to_phantom;; s2r*) echo synth_to_real;; *) echo all;; esac; }

log "phase A3: synthetic-augmented folds (val + early stop, max $MAXSTEPS) || trees"
for spec in s2r_s0:1.0 p2c_syn_s0:0.5 c2p_syn_s0:0.5; do
  n=${spec%%:*}; sy=${spec##*:}; mkdir -p runs/$n
  $PY code/train.py --cache features/cache --fold $(fold_of $n) --val 1 --val_every 1000 --patience 3 \
      --steps $MAXSTEPS --feat wide --synth $sy --out runs/$n > runs/$n/train.log 2>&1 &
  sleep 60   # stagger bank generation / data loading
done
( for spec in tree_s2r:1.0 tree_p2c_syn:0.5 tree_c2p_syn:0.5; do
    n=${spec%%:*}; sy=${spec##*:}; mkdir -p runs/$n
    $PY code/tree_head.py --cache features/cache --fold $(fold_of ${n#tree_}) --feat wide --synth $sy \
        --out runs/$n > runs/$n/train.log 2>&1
  done ) &
wait
log "phase A3 done"

N=$($PY - <<'EOF'
import json, os
s = [json.load(open(f"runs/{n}/metrics.json")).get("best_step", 6000) for n in ("p2c_syn_s0", "c2p_syn_s0", "s2r_s0")
     if os.path.exists(f"runs/{n}/metrics.json")]
print(max(5000, int(round(sum(s) / max(len(s), 1) / 1000.0)) * 1000) if s else 6000)
EOF
)
log "phase B3: final models on all real data + synthetic, $N steps, 3 seeds || tree_all_syn || fusion on folds"
for s in 0 1 2; do
  mkdir -p runs/all_syn_s$s
  $PY code/train.py --cache features/cache --fold all --seed $s --steps $N --feat wide --synth 0.5 \
      --out runs/all_syn_s$s > runs/all_syn_s$s/train.log 2>&1 &
  sleep 60
done
( mkdir -p runs/tree_all_syn
  $PY code/tree_head.py --cache features/cache --fold all --feat wide --synth 0.5 --out runs/tree_all_syn \
      > runs/tree_all_syn/train.log 2>&1
  for n in p2c_syn c2p_syn s2r; do
    t=runs/tree_$n; c=runs/${n}_s0; [ $n = s2r ] && c=runs/s2r_s0
    mkdir -p ${t}_fuse
    $PY code/tree_head.py --cache features/cache --fold $(fold_of $n) --feat wide --load_tree $t/tree.pkl \
        --cnn $c/model.pt --out ${t}_fuse > ${t}_fuse/train.log 2>&1
  done ) &
wait
log "phase B3 done"

log "phase C3: counting, calibration, demo, public unseen-drone test, report"
FINAL="runs/all_syn_s0/model.pt runs/all_syn_s1/model.pt runs/all_syn_s2/model.pt"
TREE=runs/tree_all_syn/tree.pkl
$PY code/count_eval.py --cache features/cache --out reports/counting_v3.json > runs/counting_v3.log 2>&1
$PY code/infer.py --model $FINAL --tree $TREE --session data/20261207_line/background/0003_bg_Outdoor_175914 \
    --calibrate reports/site_thr_v3.json > runs/calibrate_v3.log 2>&1
$PY code/infer.py --model $FINAL --tree $TREE --session data/20261207_line/drone/0004_drone_181344 \
    --thr_file reports/site_thr_v3.json > reports/demo_v3_drone_0004.jsonl 2> runs/infer_v3.err
$PY code/infer.py --model $FINAL --tree $TREE --session data/20261207_line/background/0004_bg_Outdoor_181010 \
    --thr_file reports/site_thr_v3.json > reports/demo_v3_bg_0004.jsonl 2>> runs/infer_v3.err
if [ -f code/eval_public.py ] && grep -q FETCH_DONE data_public/fetch.log 2>/dev/null; then
  for m in s2r:runs/s2r_s0/model.pt:runs/tree_s2r/tree.pkl final:"$FINAL":$TREE; do
    IFS=: read -r name mods tr <<< "$m"
    $PY code/eval_public.py --cache features/cache --public data_public --model $mods --tree $tr \
        --out reports/public_unseen_$name.json > runs/public_$name.log 2>&1
  done
fi
$PY code/make_report.py . > /dev/null
log "done -> reports/RESULTS.md"
