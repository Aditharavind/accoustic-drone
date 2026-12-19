#!/bin/bash
# Unattended follow-up to run_v4.sh (does not modify it). Started detached with setsid/nohup, so it keeps
# running when the Claude chat or SSH session is closed. Log: runs/post_v4.log (12-hour times).
#  stage 1: wait for "phase A4 done" -> session_eval (CPU only, niced) on v4 + v3 fold models with the
#           supervisor's calibration sets -> compare_v4.py -> reports/V4_SESSION_COMPARISON.md
#  stage 2: wait for run_v4.sh to exit -> pipeline end status -> reports/V4_FINAL_STATUS.md
# Each stage appends a short note to CONTEXT.md only when nobody has edited it in the last 2 min.
cd "$(dirname "$0")/.." || exit 1
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
PIPE_PID=${1:-}
LOG=runs/post_v4.log
log() { echo "[$(date '+%Y-%m-%d %I:%M %p')] $*" >> $LOG; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 MKL_NUM_THREADS=16

ctx_append() {  # $1 = file with the text; append-only, never rewrites CONTEXT.md
  $PY - "$1" <<'EOF' >> runs/post_v4.log 2>&1
import hashlib, os, sys, time
txt = open(sys.argv[1]).read()
for _ in range(120):                      # up to 1 hour
    st = os.stat("CONTEXT.md")
    if time.time() - st.st_mtime > 120:   # owner not editing right now
        h = hashlib.md5(open("CONTEXT.md", "rb").read()).hexdigest()
        time.sleep(3)
        if hashlib.md5(open("CONTEXT.md", "rb").read()).hexdigest() == h:
            with open("CONTEXT.md", "a") as f:
                f.write(txt)
            print("CONTEXT.md appended"); sys.exit(0)
    time.sleep(30)
print("CONTEXT.md busy for 1 h: note left only in reports/")
EOF
}

P2C_CAL="20261205_line__background__0001_bg_frontyard_173716 20261205_line__background__0005_bg_frontyard_181242 20261207_line__background__0002_bg_frontyard_175743"
C2P_CAL="20261204_line__background__0001_bg_frontyard_170921 20261205_line__background__0003_bg_frontyard_174410"

se() {  # name fold calib "models" [tree]
  local name=$1 fold=$2 cal=$3 models=$4 tree=$5 targs=""
  for m in $models; do [ -f $m ] || { log "skip $name: missing $m"; return; }; done
  if [ -n "$tree" ]; then [ -f $tree ] || { log "skip $name: missing $tree"; return; }; targs="--tree $tree"; fi
  local cargs=""; [ -n "$cal" ] && cargs="--calib_sessions $cal"
  log "session_eval $name"
  nice -n 10 timeout 7200 $PY code/session_eval.py --cache features/cache --fold $fold --model $models $targs \
      $cargs --out runs/session_eval/$name.json > runs/session_eval/$name.log 2>&1 \
      && log "  ok: $(grep -m1 '^pooled_val' runs/session_eval/$name.log)" || log "  FAILED $name (see runs/session_eval/$name.log)"
}

log "post_v4 started (pid $$), waiting for 'phase A4 done' in runs/pipeline_v4.log"
mkdir -p runs/session_eval
until grep -q "phase A4 done" runs/pipeline_v4.log; do
  if [ -n "$PIPE_PID" ] && ! kill -0 $PIPE_PID 2>/dev/null; then log "run_v4.sh exited before phase A4 done"; break; fi
  sleep 120
done
log "stage 1: session-level evaluation (CPU)"
se v4_c2p_cnn      chinese_to_phantom "$C2P_CAL" runs/c2p_v4_s0/model.pt
se v4_c2p_cnn_tree chinese_to_phantom "$C2P_CAL" runs/c2p_v4_s0/model.pt runs/tree_c2p_v4/tree.pkl
se v4_p2c_cnn      phantom_to_chinese "$P2C_CAL" runs/p2c_v4_s0/model.pt
se v4_p2c_cnn_tree phantom_to_chinese "$P2C_CAL" runs/p2c_v4_s0/model.pt runs/tree_p2c_v4/tree.pkl
se v4_s2r_cnn_tree synth_to_real      ""         runs/s2r_v4_s0/model.pt runs/tree_s2r_v4/tree.pkl
se v3_c2p_cnn      chinese_to_phantom "$C2P_CAL" runs/c2p_syn_s0/model.pt
se v3_c2p_cnn_tree chinese_to_phantom "$C2P_CAL" runs/c2p_syn_s0/model.pt runs/tree_c2p_syn/tree.pkl
se v3_p2c_cnn      phantom_to_chinese "$P2C_CAL" runs/p2c_syn_s0/model.pt
se v3_p2c_cnn_tree phantom_to_chinese "$P2C_CAL" runs/p2c_syn_s0/model.pt runs/tree_p2c_syn/tree.pkl
VERDICT=$($PY code/compare_v4.py 2>> $LOG)
log "stage 1 done: $VERDICT"
cat > runs/post_v4_note1.md <<EOF

### J. Automatic v4 session evaluation ($(date '+%I:%M %p'), code/post_v4.sh, no chat needed)
- Results: \`reports/V4_SESSION_COMPARISON.md\` (session-level, matched supervisor calibration sets, CPU).
- Verdict (PROVISIONAL, needs human review): $VERDICT
- The gate in \`runs/gate_v4.txt\` uses window Pd@1%; this session-level check is the one in sections 12-13.
EOF
ctx_append runs/post_v4_note1.md

log "stage 2: waiting for run_v4.sh to exit"
if [ -n "$PIPE_PID" ]; then while kill -0 $PIPE_PID 2>/dev/null; do sleep 120; done
else until grep -qE "all done|pipeline done|FAILED" runs/pipeline_v4.log; do sleep 120; done; fi
{
  echo "# v4 pipeline final status ($(date '+%I:%M %p, %d %b %Y'))"; echo
  echo '```'; grep -E "phase|GATE|final configuration|done|FAILED|missing|error" runs/pipeline_v4.log | tail -40; echo '```'; echo
  echo "Session-level verdict: $VERDICT"; echo
  echo "Outputs present:"; ls -1 reports/*v4* runs/all_v4_s*/model.pt runs/tree_all_v4/tree.pkl 2>/dev/null | sed 's/^/- /'
} > reports/V4_FINAL_STATUS.md
log "stage 2 done: reports/V4_FINAL_STATUS.md"
cat > runs/post_v4_note2.md <<EOF

### K. v4 pipeline finished ($(date '+%I:%M %p'))
- Status and output list: \`reports/V4_FINAL_STATUS.md\`. Confuser (ESC fold 5) and public-drone results are in the \`reports/*v4*\` files listed there.
- Until a person reviews section J, the supervisor hybrid stays the demo detector.
EOF
ctx_append runs/post_v4_note2.md
log "post_v4 finished"
