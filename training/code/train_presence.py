"""Train and evaluate a binary CPU detector with independent calibration sessions.

Run cache_presence.py and augment_presence.py first. Optional V3 scores come from baseline_scores.py.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from skyear.data import make_split
from skyear.presence import FS, HOP, WIN, array_scores, decisions

OUT = Path('runs/supervisor')
FOLDS = {'p2c': 'phantom_to_chinese', 'c2p': 'chinese_to_phantom'}
QUANTILE = 0.995


def protocol(index, fold, diverse=False):
    if fold in FOLDS:
        split = make_split(index, FOLDS[fold], val=True)
        train = split['train']
        cal = [e for e in split['val'] if e['label'] == 'background']
        test = split['test']
    else:
        # Deployable model uses both drone models, reserving the entire newest day for evaluation.
        entries = [e for e in index if e['role'] == 'main']
        cal = [e for e in make_split(index, FOLDS['c2p'], True)['val'] if e['label'] == 'background']
        test = [e for e in entries if e['date'] == '20261207_line']
        train = [e for e in entries if e not in cal + test]
    # Dec 6 has persistent machinery hum which is absent from the other training days.
    # Teach the classifier about it, keeping calibration on separate outdoor recordings.
    if diverse:
        train += [e for e in cal if e['date'] == '20261206_line']
        cal = [e for e in cal if e['date'] != '20261206_line']
    train = [e for e in train if not any(q['discontinuities'] for q in e['qc'].values())]
    ids = {k: [e['id'] for e in group] for k, group in [('train', train), ('calibration', cal), ('test', test)]}
    combined = sum(ids.values(), [])
    if len(combined) != len(set(combined)):
        raise ValueError('Recordings overlap across roles')
    if fold in FOLDS:
        assert not {e['model'] for e in train if e['model']} & {e['model'] for e in test if e['model']}
    return ids


def fit(ids, cache, entries, paired):
    x, y, weights = [], [], []
    for sid in ids:
        features, valid = cache[sid]
        a = features[valid]
        if not len(a):
            continue
        x.append(a)
        y.append(np.full(len(a), int(entries[sid]['label'] == 'drone')))
        # Each session contributes equal mass within its class regardless of duration.
        weights.append(np.full(len(a), 1 / len(a)))
    w, labels = np.concatenate(weights), np.concatenate(y)
    for label in (0, 1):
        w[labels == label] /= w[labels == label].sum()
    if paired is not None:
        if not set(paired['background']).issubset(ids):
            raise ValueError('Augmentation contains a held-out recording')
        x.append(paired['feat'])
        y.append(paired['label'])
        w = np.r_[w, np.full(len(y[-1]), 2 / len(y[-1]))]
    clf = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=6, random_state=17, n_jobs=4)
    clf.fit(np.concatenate(x), np.concatenate(y), sample_weight=w)
    clf.n_jobs = 1
    return clf


def threshold_from(cal_scores):
    x = np.concatenate(cal_scores)
    x = x[np.isfinite(x)]
    if not len(x):
        raise ValueError('No valid calibration audio')
    return float(np.quantile(x, QUANTILE))


def metrics(split, entries, scores):
    threshold = threshold_from([scores[s] for s in split['calibration']])
    rows, pos, neg = {}, [], []
    for sid in split['test']:
        y = entries[sid]['label'] == 'drone'
        s = scores[sid]
        (pos if y else neg).append(s)
        alarms = decisions(s, threshold)
        starts = np.flatnonzero(alarms & ~np.r_[False, alarms[:-1]])
        rows[sid] = dict(label=entries[sid]['label'], windows=len(s), blind=int((~np.isfinite(s)).sum()),
                         hits=int((s > threshold).sum()), active=int(alarms.sum()), onsets=len(starts),
                         first_alarm_s=float((WIN + starts[0]*HOP)/FS) if len(starts) else None)
    positives = [r for r in rows.values() if r['label'] == 'drone']
    negatives = [r for r in rows.values() if r['label'] == 'background']
    p, n = np.concatenate(pos), np.concatenate(neg)
    # Blind windows count as misses for recall. Only finite samples contribute to diagnostic ROC.
    pv, nv = p[np.isfinite(p)], n[np.isfinite(n)]
    y = np.r_[np.ones(len(pv)), np.zeros(len(nv))]
    return dict(threshold=threshold, calibration_quantile=QUANTILE,
                drone_sessions=len(positives), sessions_detected=sum(r['onsets'] > 0 for r in positives),
                positive_windows=len(p), positive_blind=len(p)-len(pv),
                recall=float((p > threshold).mean()), alarm_coverage=sum(r['active'] for r in positives)/len(p),
                background_windows=len(n), background_valid_minutes=len(nv)*HOP/FS/60,
                false_positive_fraction=float((nv > threshold).mean()),
                false_alarm_onsets=sum(r['onsets'] for r in negatives),
                background_alarm_seconds=sum(r['active'] for r in negatives)*HOP/FS,
                diagnostic_auc=float(roc_auc_score(y, np.r_[pv, nv])),
                diagnostic_pd_at_1pct=float((p > np.quantile(nv, .99)).mean()), sessions=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diverse', action='store_true', help='train on the machinery recording')
    ap.add_argument('--unaugmented', action='store_true', help='independent ablation, saves separate files')
    ap.add_argument('--compare-only', action='store_true', help='score V3 from baseline_scores.py')
    args = ap.parse_args()
    if args.diverse and (args.unaugmented or args.compare_only):
        ap.error('Choose a single experiment')
    idx = json.loads(Path('features/cache/index.json').read_text())
    entries = {e['id']: e for e in idx}
    cache = {}
    for sid in entries:
        with np.load(OUT/'features'/(sid+'.npz')) as f:
            cache[sid] = f['feat'], f['valid']
    name = 'v3' if args.compare_only else ('unaugmented' if args.unaugmented else 'presence')
    if args.diverse:
        name = 'diverse'
    paired = dict(np.load(OUT/'paired.npz')) if name in ('presence', 'diverse') else None
    summary = {}
    for fold in (list(FOLDS) if args.compare_only else [*FOLDS, 'day7']):
        split = protocol(idx, fold, args.diverse)
        if args.compare_only:
            scores = {k: x.mean(1) for k, x in np.load(OUT/(fold+'_v3.npz')).items()}
        else:
            clf = fit(split['train'], cache, entries, paired)
            scores = {s: array_scores(clf, *cache[s]) for s in split['calibration'] + split['test']}
        m = metrics(split, entries, scores)
        if not args.compare_only:
            with (OUT/(name+'_'+fold+'.pkl')).open('wb') as stream:
                pickle.dump(dict(classifier=clf, threshold=m['threshold'], split=split, format_version=1), stream)
        else:
            # The older CNN used its validation sessions for checkpoint selection too.
            split['train'] = [e['id'] for e in make_split(idx, FOLDS[fold], True)['train']]
        summary[fold] = dict(split=split, metrics=m)
        print(name, fold, {k: round(v, 4) for k, v in m.items() if k != 'sessions'}, flush=True)
    Path('reports', name + '_fixed.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
