"""Package the model, calibrate only on separate backgrounds and compare matched protocols."""
import json
from pathlib import Path
import pickle
import numpy as np
from skyear.hybrid import combine, digest, smooth
from skyear.presence import array_scores
from train_presence import OUT, metrics


def evaluate(fold, idx):
    prefix = 'p2c' if fold == 'p2c' else 'c2p'
    cnn = Path('runs')/(prefix+'_syn_s0')/'model.pt'
    forest = OUT/('diverse_'+fold+'.pkl')
    with forest.open('rb') as f:
        bundle = pickle.load(f)
    split = bundle['split']
    with np.load(OUT/(prefix+'_v3.npz')) as f:
        logits = dict(f)
    baseline, hybrid = {}, {}
    for sid in split['calibration'] + split['test']:
        with np.load(OUT/'features'/(sid+'.npz')) as f:
            x, valid = f['feat'], f['valid']
        # Same calibration IDs and validity policy for both methods.
        scores = array_scores(bundle['classifier'], x, valid)
        n = valid.sum(1)
        baseline[sid] = np.divide((logits[sid]*valid).sum(1), n, out=np.full(len(n), np.nan), where=n>0)
        hybrid[sid] = smooth(combine(logits[sid], scores, valid))
    variants = dict(v3=baseline, v3_smoothed={k:smooth(v) for k,v in baseline.items()}, hybrid=hybrid)
    results = {k: metrics(split, idx, v) for k, v in variants.items()}
    for key, m in results.items():
        print(fold, key, m['sessions_detected'], round(m['recall'], 3), m['false_alarm_onsets'])
    config = dict(cnn=str(cnn), cnn_sha256=digest(cnn), forest=str(forest), forest_sha256=digest(forest),
                  threshold=results['hybrid']['threshold'], alpha=.25, calibration=split['calibration'],
                  fold=fold, purpose='binary acoustic presence', version=1)
    (OUT/('hybrid_'+fold+'.json')).write_text(json.dumps(config, indent=2)+'\n')
    report = dict(forest_split=split, cnn_fold=prefix, metrics=results)
    if fold == 'day7':
        # Same site reference as the original demo plan, removed from test in this comparison.
        ref = [s for s in split['test'] if '0003_bg_Outdoor_175914' in s]
        assert len(ref) == 1
        site = dict(split, calibration=ref, test=[s for s in split['test'] if s not in ref])
        report['site'] = {k: metrics(site, idx, v) for k, v in variants.items()}
        config.update(threshold=report['site']['hybrid']['threshold'], calibration=ref)
        (OUT/'hybrid_site.json').write_text(json.dumps(config, indent=2)+'\n')
    return report


if __name__ == '__main__':
    idx = {e['id']:e for e in json.loads(Path('features/cache/index.json').read_text())}
    res = {f:evaluate(f, idx) for f in ['p2c', 'c2p', 'day7']}
    Path('reports/hybrid_comparison.json').write_text(json.dumps(res, indent=2, allow_nan=False)+'\n')
