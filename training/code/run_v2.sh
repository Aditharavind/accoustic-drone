#!/usr/bin/env bash
# v2 pipeline (date-disjoint test background, no broadband-level features): longer training with validation-based checkpoint selection + early stopping,
# gradient-boosted trees (pruned on validation), CNN+tree fusion, final ensemble, report.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
MAXSTEPS=${MAXSTEPS:-10000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TRAIN_THREADS=6
log() { echo "[$(date '+%F %T')] $*"; }

log "phase A: long folds (val + early stop, max $MAXSTEPS steps) || trees"
for f in p2c:phantom_to_chinese c2p:chinese_to_phantom; do
  n=${f%%:*}; fold=${f##*:}; mkdir -p runs/${n}_long_s0
  $PY code/train.py --cache features/cache --fold $fold --val 1 --val_every 1000 --patience 4 \
      --steps $MAXSTEPS --out runs/${n}_long_s0 > runs/${n}_long_s0/train.log 2>&1 &
done
( for f in p2c:phantom_to_chinese c2p:chinese_to_phantom; do
    n=${f%%:*}; fold=${f##*:}; mkdir -p runs/tree_$n
    $PY code/tree_head.py --cache features/cache --fold $fold --out runs/tree_$n > runs/tree_$n/train.log 2>&1
  done ) &
wait
log "phase A done"

# final step count = mean validation-selected step of the two folds (rounded to 1000, >= 4000)
N=$($PY - <<'EOF'
import json
s = [json.load(open(f"runs/{n}_long_s0/metrics.json")).get("best_step", 4000) for n in ("p2c", "c2p")]
print(max(4000, int(round(sum(s) / len(s) / 1000.0)) * 1000))
EOF
)
log "phase B: final models on all data, $N steps, 3 seeds || re-fuse trees with long CNNs"
for s in 0 1 2; do
  mkdir -p runs/all_long_s$s
  $PY code/train.py --cache features/cache --fold all --seed $s --steps $N --out runs/all_long_s$s \
      > runs/all_long_s$s/train.log 2>&1 &
done
wait
for n in p2c c2p; do
  mkdir -p runs/tree_${n}_longfuse
  $PY code/tree_head.py --cache features/cache --fold $( [ $n = p2c ] && echo phantom_to_chinese || echo chinese_to_phantom ) \
      --load_tree runs/tree_$n/tree.pkl --cnn runs/${n}_long_s0/model.pt --out runs/tree_${n}_longfuse \
      > runs/tree_${n}_longfuse/train.log 2>&1
done
mkdir -p runs/tree_all
$PY code/tree_head.py --cache features/cache --fold all --out runs/tree_all > runs/tree_all/train.log 2>&1
log "phase B done"

log "counting, calibration, demo"
$PY code/count_eval.py --cache features/cache --out reports/counting.json > runs/counting.log 2>&1
FINAL="runs/all_long_s0/model.pt runs/all_long_s1/model.pt runs/all_long_s2/model.pt"
$PY code/infer.py --model $FINAL --session data/20261207_line/background/0003_bg_Outdoor_175914 \
    --calibrate reports/site_thr.json > runs/calibrate.log 2>&1
$PY code/infer.py --model $FINAL --session data/20261207_line/drone/0004_drone_181344 \
    --thr_file reports/site_thr.json > reports/demo_drone_0004.jsonl 2> runs/infer.err
$PY code/infer.py --model $FINAL --session data/20261207_line/background/0004_bg_Outdoor_181010 \
    --thr_file reports/site_thr.json > reports/demo_bg_0004.jsonl 2>> runs/infer.err
$PY code/make_report.py . > /dev/null
log "done -> reports/RESULTS.md"
