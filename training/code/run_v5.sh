#!/bin/bash
# v5 = v3_final settings + Dec 17 field training split (CONTEXT.md section L). Detached; log runs/pipeline_v5.log
cd "$(dirname "$0")/.." || exit 1
PY=~/Desktop/R/miniconda3/envs/drone/bin/python
LOG=runs/pipeline_v5.log
log() { echo "[$(date '+%Y-%m-%d %I:%M %p')] $*" >> $LOG; }
V3="--feat wide_v3 --render v3"
N=6000

log "v5 started (pid $$)"
# ---- merged cache: old real data + Dec 17 train split, R001a oversampled x5 via aliases (symlinks only)
$PY - <<'EOF' >> $LOG 2>&1
import json, os
out = "features/cache_v5"; os.makedirs(out, exist_ok=True)
old = json.load(open("features/cache/index.json")); new = json.load(open("features/cache_1217_train/index.json"))
idx = []
def link(src_cache, e, alias=None):
    sid = alias or e["id"]; d = os.path.join(out, sid)
    if not os.path.lexists(d): os.symlink(os.path.abspath(os.path.join(src_cache, e["id"])), d)
    idx.append(dict(e, id=sid))
for e in old: link("features/cache", e)
for e in new:
    link("features/cache_1217_train", e)
    if e["label"] == "background":
        for k in range(1, 5): link("features/cache_1217_train", e, alias=f"{e['id']}__dup{k}")
json.dump(idx, open(os.path.join(out, "index.json"), "w"), indent=1)
test = {e["id"] for e in json.load(open("features/cache_1217_test/index.json"))}
assert not test & {e["id"].split("__dup")[0] for e in idx}, "test session leaked into the v5 cache"
print("cache_v5:", len(idx), "entries (", len(old), "old +", len(idx) - len(old), "Dec 17 incl. 4 bg aliases )")
EOF
[ -f features/cache_v5/index.json ] || { log "FAILED: cache_v5"; exit 1; }

log "training all_v5 seeds 0-2, $N steps (v3 settings)"
for s in 0 1 2; do
  mkdir -p runs/all_v5_s$s
  $PY code/train.py --cache features/cache_v5 --fold all --seed $s --steps $N --synth 0.5 $V3 \
      --out runs/all_v5_s$s > runs/all_v5_s$s/train.log 2>&1 &
  sleep 90
done
wait
for s in 0 1 2; do [ -f runs/all_v5_s$s/model.pt ] && log "  all_v5_s$s: $(tail -1 runs/all_v5_s$s/train.log)" || log "  FAILED all_v5_s$s: $(tail -2 runs/all_v5_s$s/train.log | tr '\n' ' ')"; done
MODELS=$(ls runs/all_v5_s{0,1,2}/model.pt 2>/dev/null | tr '\n' ',' | sed 's/,$//')
[ -n "$MODELS" ] || { log "FAILED: no v5 model"; exit 1; }

# ---- frontyard threshold, same recording as the other presets (export_hf/thr_*.json)
$PY code/infer.py --model $(echo $MODELS | tr ',' ' ') --session data/20261207_line/background/0003_bg_Outdoor_175914 \
    --calibrate export_hf/thr_v5.json > runs/calibrate_v5.log 2>&1 && log "frontyard thr: $(cat export_hf/thr_v5.json | tr -d '\n ')"

# ---- Dec 17 held-out split (selection set; development data per CONTEXT.md 14)
$PY code/eval_1217.py --test_cache features/cache_1217_test --cal_cache features/cache_1217_train \
    --out reports/eval_1217_v5.json --det \
    v3_final=runs/all_v4_s0/model.pt,runs/all_v4_s1/model.pt,runs/all_v4_s2/model.pt@export_hf/thr_v3_final.json \
    v5=$MODELS@export_hf/thr_v5.json > runs/eval_1217_v5.log 2>&1 && log "eval done -> reports/eval_1217_v5.md"

VERDICT=$($PY - <<'EOF'
import json
d = json.load(open("reports/eval_1217_v5.json")); S = d["sessions"]
def summ(name):
    r = d["detectors"][name]["results"]["site"]["sessions"]
    dr = [v for k, v in r.items() if S[k]["label"] == "drone"]; bg = [v for k, v in r.items() if S[k]["label"] == "background"]
    return dict(missed=sum(not v["detected"] for v in dr), cov=sum(v["coverage"] for v in dr) / len(dr),
                fa=sum(v["onsets"] for v in bg), fa_s=sum(v["alarm_seconds"] for v in bg))
a, b = summ("v3_final"), summ("v5")
ok = b["fa"] <= a["fa"] and b["fa_s"] <= a["fa_s"] and b["missed"] <= a["missed"] and b["cov"] > a["cov"]
print(("v5 BETTER (selection set, provisional)" if ok else "v5 NOT better: keep v3_final") +
      f" | v3_final: missed {a['missed']}, mean coverage {a['cov']:.3f}, FA {a['fa']} ({a['fa_s']} s)"
      f" | v5: missed {b['missed']}, mean coverage {b['cov']:.3f}, FA {b['fa']} ({b['fa_s']} s)")
EOF
)
log "verdict: $VERDICT"
{ echo "# v5 vs v3_final on the Dec 17 held-out split ($(date '+%I:%M %p, %d %b %Y'))"; echo
  echo "Selection set, not a fresh test: Dec 17 is development data per CONTEXT.md section 14. Site threshold = 99.5th pct on R001a (~60 windows)."; echo
  echo "**$VERDICT**"; echo; cat reports/eval_1217_v5.md; } > reports/V5_RESULTS.md

cat > runs/pipeline_v5_note.md <<EOF

### M. v5 finished ($(date '+%I:%M %p'), code/run_v5.sh, no chat needed)
- $VERDICT
- Table: \`reports/V5_RESULTS.md\`. Models: \`runs/all_v5_s{0,1,2}\`. Frontyard threshold: \`export_hf/thr_v5.json\`. No deployment change made.
EOF
$PY - <<'EOF' >> $LOG 2>&1
import hashlib, os, time
txt = open("runs/pipeline_v5_note.md").read()
for _ in range(120):
    if time.time() - os.stat("CONTEXT.md").st_mtime > 120:
        h = hashlib.md5(open("CONTEXT.md", "rb").read()).hexdigest(); time.sleep(3)
        if hashlib.md5(open("CONTEXT.md", "rb").read()).hexdigest() == h:
            open("CONTEXT.md", "a").write(txt); print("CONTEXT.md appended"); break
    time.sleep(30)
EOF
log "v5 pipeline finished"
