"""One-shot fixed-threshold replay of completed V4 folds. Never selects or replaces weights."""
import argparse
import json
import time
from pathlib import Path
import traceback

import numpy as np
from baseline_scores import evaluate_run
from skyear.hybrid import digest, smooth
from train_presence import OUT, metrics

FOLDS = {'c2p': 'chinese_to_phantom', 'p2c': 'phantom_to_chinese', 's2r': 'synth_to_real'}


def compare(info, arrays, entries):
    val_ids = [s for s in info['val_sessions'] if entries[s]['label'] == 'background']
    test = info['test_sessions']
    train = info['train_sessions']
    if set(val_ids) & set(test) or set(train) & (set(test) | set(val_ids)):
        raise ValueError("Calibration/test/train recording overlap")
    signals = {}
    for sid in val_ids+test:
        with np.load(OUT/'features'/(sid+'.npz')) as f:
            valid = f['valid']
        x = arrays[sid]
        if x.shape != valid.shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid scores for {sid}")
        count = valid.sum(1)
        signals[sid] = np.divide((x * valid).sum(1), count, out=np.full(len(x), np.nan), where=count>0)
    report = {'fold': info['fold'], 'test_sessions':test, 'background_diagnostics':{}}
    for sid in val_ids:
        report['background_diagnostics'][sid] = np.nanpercentile(signals[sid], [50, 99.5]).tolist()
    conditions = {'pooled':val_ids, 'outdoor':[s for s in val_ids if not s.startswith('20261206_')]}
    site = [s for s in test if '0003_bg_Outdoor_175914' in s]
    if site:
        conditions['site'] = site
    for name, cal in conditions.items():
        split = dict(calibration=cal, test=[s for s in test if s not in cal])
        report[name] = dict(calibration=cal, raw=metrics(split, entries, signals),
                            smoothed=metrics(split, entries, {s:smooth(x) for s,x in signals.items()}))
    return report


def check(prefix):
    run = Path("runs") / (prefix+"_v4_s0")
    manifest = run/"metrics.json"
    if not manifest.is_file() or not (run/"model.pt").is_file():
        return False
    try:
        info = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return False
    if info["fold"] != FOLDS[prefix]:
        raise ValueError("Unexpected V4 fold")
    sha = digest(run/"model.pt")
    print("Checking", run, sha, flush=True)
    dst = OUT/(prefix+"_v4.npz")
    evaluate_run(run, dst, workers=6)
    if digest(run/"model.pt") != sha:
        raise ValueError("Checkpoint changed during scoring")
    entries = {e['id']:e for e in json.loads(Path('features/cache/index.json').read_text())}
    with np.load(dst) as arrays:
        result = compare(info, arrays, entries)
    result.update(checkpoint_sha256=sha, run=str(run), step=info["best_step"])
    path = Path('reports') / (prefix+'_v4_fixed.json')
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print("Complete", path, flush=True)
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--wait-hours', type=float, default=0)
    args = ap.parse_args()
    pending = list(FOLDS)
    failed = []
    until = time.monotonic() + args.wait_hours*3600
    print("CPU replay awaiting completed V4 checkpoints", pending, flush=True)
    while pending:
        for p in list(pending):
            try:
                if check(p):
                    pending.remove(p)
            except Exception:
                traceback.print_exc()
                failed.append(p)
                pending.remove(p)
        if time.monotonic() >= until:
            break
        if pending:
            time.sleep(90)
    print("Pending", pending, "failed", failed, flush=True)
    raise SystemExit(int(bool(pending or failed)))
