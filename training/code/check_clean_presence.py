"""Compare the fixed detector and its interference filter on whole recordings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from detect_presence import load_session
from skyear.clean_presence import correction, updates
from skyear.hybrid import Hybrid, combine, smooth
from skyear.presence import array_scores, decisions, FS, WIN, HOP

OUT = Path('runs/clean_presence')
SUP = Path('runs/supervisor')


def stats(alarms):
    ix = np.flatnonzero(alarms & ~np.r_[False, alarms][:-1])
    return dict(onsets=len(ix), active=int(alarms.sum()), seconds=float(alarms.sum()*HOP/FS),
                first_s=float((WIN+ix[0]*HOP)/FS) if len(ix) else None)


def compare(arrays, raw, valid, lost, cfg):
    penalty = correction(arrays, valid)
    original = decisions(smooth(raw, cfg['alpha']), cfg['threshold'])
    rows = list(updates(raw, valid, lost, penalty, cfg))
    cleaned = np.array([r['alarm'] for r in rows if 't_s' in r], dtype=bool)
    assert len(cleaned) == len(raw)
    assert not cleaned[~valid.any(1)].any()
    return dict(windows=len(raw), blind=int((~valid.any(1)).sum()),
                baseline=stats(original), clean=stats(cleaned))


def historical(fold):
    cfg = json.loads((SUP/f'hybrid_{fold}.json').read_text())
    model = Hybrid(cfg)
    comparison = json.loads(Path('reports/hybrid_comparison.json').read_text())[fold]
    split = comparison['forest_split']
    assert set(cfg['calibration']).isdisjoint(split['test'])
    assert set(split['train']).isdisjoint(split['test'])
    results = {}
    with np.load(SUP/(comparison['cnn_fold']+'_v3.npz')) as cache:
        for sid in split['test']:
            with np.load(SUP/'features'/(sid+'.npz')) as f:
                valid = f['valid']
                forest = array_scores(model.forest, f['feat'], valid)
                raw = combine(cache[sid], forest, valid)
                arrays = [np.load(Path('features/cache')/sid/(a+'.npy'), mmap_mode='r')
                          for a in ('A8', 'B2', 'C9')]
                row = compare(arrays, raw, valid, f['gaps'], cfg)
            ref = comparison['metrics']['hybrid']['sessions'][sid]
            assert row['baseline']['active'] == ref['active']
            assert row['baseline']['onsets'] == ref['onsets']
            results[sid] = dict(group=ref['label'], **row)
    return results


def field(root, cached):
    cfg = json.loads((SUP/'hybrid_day7.json').read_text())
    model = Hybrid(cfg)
    results = {}
    with (root/'index.csv').open(encoding='utf-8-sig') as stream:
        for meta in csv.DictReader(stream):
            name = meta['folder']
            if cached:
                path = OUT/'cache'/name[:4]
                arrays = [np.load(str(path)+f'_{i}.npy', mmap_mode='r') for i in range(3)]
                with np.load(str(path)+'.npz') as f:
                    raw, valid, lost = f['raw'], f['valid'], f['lost']
            else:
                arrays = load_session(root/name)
                raw, valid, lost = model.score(arrays)
            row = compare(arrays, raw, valid, lost, cfg)
            group = meta['type'] if row['windows'] else 'too_short'
            results[name] = dict(group=group, drone=meta['drone'], duration_s=float(meta['duration_s']), **row)
    return results


def summarize(results):
    groups = {}
    for group in sorted(set(r['group'] for r in results.values())):
        rows = [r for r in results.values() if r['group']==group]
        item = dict(sessions=len(rows), windows=sum(r['windows'] for r in rows),
                    blind=sum(r['blind'] for r in rows))
        for key in ('baseline','clean'):
            alarms = [r[key] for r in rows]
            times = [r['first_s'] for r in alarms if r['onsets']]
            item[key] = dict(sessions=len(times), onsets=sum(r['onsets'] for r in alarms),
                             seconds=sum(r['seconds'] for r in alarms),
                             median_first_s=float(np.median(times)) if times else None,
                             active=sum(r['active'] for r in alarms))
        groups[group] = item
    return groups


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--field', type=Path, default=Path('data_new/20261217/drone data 17-12-2026/data'))
    ap.add_argument('--cached-dec17', action='store_true', help='Use the frozen December 17 baseline cache')
    ap.add_argument('--historical-only', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    reports = {}
    for fold in ('day7','c2p','p2c','dec17'):
        if fold=='dec17' and args.historical_only:
            break
        rows = field(args.field, args.cached_dec17) if fold=='dec17' else historical(fold)
        reports[fold] = dict(summary=summarize(rows), sessions=rows)
        print(fold, reports[fold]['summary'], flush=True)
    file = 'history.json' if args.historical_only else 'metrics.json'
    (OUT/file).write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
