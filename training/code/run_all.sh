#!/usr/bin/env bash
# Full pipeline, sized for the shared GPU (vLLM holds ~50 GB):
# decode -> job queue of trainings (PAR at a time) -> fold ensembles -> counting -> calibration -> demo -> report
set -uo pipefail
cd "$(dirname "$0")/.."
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
STEPS=${STEPS:-4000}
PAR=${PAR:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TRAIN_THREADS=6
mkdir -p runs reports
log() { echo "[$(date '+%F %T')] $*"; }

log "cache"
$PY code/build_cache.py --data data --out features/cache --workers 12 > runs/cache.log 2>&1 || { log "cache FAILED"; exit 1; }
tail -1 runs/cache.log

# name fold width seed   (order = priority)
cat > runs/jobs.txt <<EOF
p2c_w32_s0 phantom_to_chinese 32 0
c2p_w32_s0 chinese_to_phantom 32 0
all_w32_s0 all 32 0
all_w32_s1 all 32 1
all_w32_s2 all 32 2
p2c_w32_s1 phantom_to_chinese 32 1
c2p_w32_s1 chinese_to_phantom 32 1
p2c_w32_s2 phantom_to_chinese 32 2
c2p_w32_s2 chinese_to_phantom 32 2
p2c_w64_s0 phantom_to_chinese 64 0
c2p_w64_s0 chinese_to_phantom 64 0
EOF
log "train queue: $(wc -l < runs/jobs.txt) jobs, $PAR in parallel, $STEPS steps"
export PY STEPS
xargs -P "$PAR" -L 1 bash -c 'mkdir -p runs/$0 && [ -f runs/$0/model.pt ] || $PY code/train.py --cache features/cache --fold $1 --width $2 --seed $3 --steps $STEPS --out runs/$0 > runs/$0/train.log 2>&1; echo "  done $0 (exit $?)"' < runs/jobs.txt

log "fold ensembles (width 32, 3 seeds)"
$PY code/eval_ensemble.py --cache features/cache --fold phantom_to_chinese --runs runs/p2c_w32_s{0,1,2} --out runs/ens_p2c > runs/ens_p2c.log 2>&1
$PY code/eval_ensemble.py --cache features/cache --fold chinese_to_phantom --runs runs/c2p_w32_s{0,1,2} --out runs/ens_c2p > runs/ens_c2p.log 2>&1

log "counting"
$PY code/count_eval.py --cache features/cache --out reports/counting.json > runs/counting.log 2>&1

log "calibrate + demo inference (final 3-seed ensemble; demo sessions are IN the final model's training data)"
FINAL="runs/all_w32_s0/model.pt runs/all_w32_s1/model.pt runs/all_w32_s2/model.pt"
$PY code/infer.py --model $FINAL --session data/20261207_line/background/0003_bg_Outdoor_175914 \
    --calibrate reports/site_thr.json > runs/calibrate.log 2>&1
$PY code/infer.py --model $FINAL --session data/20261207_line/drone/0004_drone_181344 \
    --thr_file reports/site_thr.json > reports/demo_drone_0004.jsonl 2> runs/infer.err
$PY code/infer.py --model $FINAL --session data/20261207_line/background/0004_bg_Outdoor_181010 \
    --thr_file reports/site_thr.json > reports/demo_bg_0004.jsonl 2>> runs/infer.err
$PY code/make_report.py . > /dev/null
log "done -> reports/RESULTS.md"
