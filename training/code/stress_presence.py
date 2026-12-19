"""Secondary simulated check. One loud 5 s excerpt per public event and all ESC-50 fold 5 clips."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import sosfiltfilt
from eval_public import collect, NEAR, _BAND
from skyear.synth import render_array
from skyear.noise import DIFFUSE
from skyear.hybrid import Hybrid
from skyear.presence import FS, decisions
from augment_presence import BANK, CACHE, OUT

L = FS * 5


def init():
    global detector, backgrounds, site_threshold
    torch.set_num_threads(1)
    detector = Hybrid(json.loads((OUT/'hybrid_day7.json').read_text()))
    site_threshold = json.loads((OUT/"hybrid_site.json").read_text())["threshold"]
    backgrounds = {p.name:[np.load(p/(a+'.npy'), mmap_mode='r') for a in ('A8','B2','C9')]
                   for p in sorted(CACHE.glob('20261207_line__background__*'))}


def one(job):
    i, kind, name, x, db = job
    # Reuse the same placement and background at different levels for a given event.
    rng = np.random.default_rng(7300+i)
    torch.manual_seed(7300+i)
    sid = rng.choice(list(backgrounds))
    start = rng.integers(0, min(map(len, backgrounds[sid]))-L+1)
    if name in DIFFUSE:
        samples = np.stack([np.roll(x, rng.integers(L)) for _ in range(24)]).reshape(3, 8, L)
        src = np.concatenate([samples.mean(1, keepdims=True)*(8./128)**.5, samples], axis=1)
    else:
        src = render_array(torch.from_numpy(np.tile(x, (3,1))), max_dist_m=5.01, realism=NEAR).numpy()
    arrays = []
    for raw, signal in zip(backgrounds[sid], src):
        bg = raw[start:start+L].astype(np.float32)
        gain = np.sqrt(np.mean(bg[:,1:]**2)) / max(1e-6, np.sqrt(np.mean(signal[1:]**2)))
        arrays.append(bg + signal.T * gain * 10**(db/20))
    rows = list(detector.replay(arrays))
    scores = [r['score'] if r['score'] is not None else np.nan for r in rows]
    return dict(id=i, kind=kind, source=name, db=db, background=sid, offset=int(start),
                scores=[r['score'] for r in rows], site_alarm=bool(decisions(scores, site_threshold).any()),
                alarm=any(r['alarm'] for r in rows), active=int(sum(r['alarm'] for r in rows)), windows=len(rows))


def loudest(x):
    if len(x) < L:
        raise ValueError('Public recording shorter than 5 s')
    energy = np.r_[0, np.cumsum(sosfiltfilt(_BAND, x)**2)]
    i = (energy[L:] - energy[:-L]).argmax()
    return x[i:i+L]


def main():
    jobs = []
    for name, clips in collect('data_public').items():
        for x in clips:
            i = len(jobs)
            a = loudest(x)
            jobs.extend((i, 'public', name, a, snr) for snr in (10, 0, -10))
    with np.load(BANK) as f:
        holdout = np.flatnonzero(f['folds'] == 5)
        noise, cats = f['clips'][holdout].astype(np.float32), f['cats'][holdout]
    with np.load(OUT/'paired.npz') as train:
        assert set(holdout).isdisjoint(train['noise_index'])
    jobs.extend((1000+int(i), 'esc50', str(c), x, 0) for i,c,x in zip(holdout,cats,noise))
    rows = []
    with ProcessPoolExecutor(max_workers=14, initializer=init) as pool, (OUT/"stress_rows.jsonl").open('w') as backup:
        for row in pool.map(one,jobs):
            print(json.dumps(row, allow_nan=False), file=backup, flush=True)
            rows.append(row)
            if len(rows)%40 == 0:
                print(len(rows), 'of', len(jobs), flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row['db']) if row['kind']=='public' else 'esc50'].append(row)
    summary = {k:dict(alarms=sum(r['alarm'] for r in v), site_alarms=sum(r['site_alarm'] for r in v), examples=len(v)) for k,v in grouped.items()}
    print(summary)
    Path('reports/hybrid_stress.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=1)+'\n')


if __name__ == '__main__':
    main()
