"""Re-render the supervisor stress test with the clean detector, keeping original results intact."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import stress_presence as stress
from skyear.clean_presence import CleanPresence


def init():
    stress.init()
    stress.detector = CleanPresence(stress.detector.config)


def main():
    jobs = []
    for name, clips in stress.collect('data_public').items():
        for clip in clips:
            i = len(jobs)
            sample = stress.loudest(clip)
            jobs.extend((i, 'public', name, sample, db) for db in (10, 0, -10))
    with np.load(stress.BANK) as f, np.load(stress.OUT/'paired.npz') as train:
        holdout = np.flatnonzero(f['folds'] == 5)
        assert set(holdout).isdisjoint(train['noise_index'])
        jobs.extend((1000+int(i), 'esc50', str(c), x, 0)
                    for i, c, x in zip(holdout, f['cats'][holdout], f['clips'][holdout].astype('f')))
    baseline = json.loads(Path('reports/hybrid_stress.json').read_text())['rows']
    assert len(jobs) == len(baseline)
    counts = defaultdict(lambda: dict(baseline=0, clean=0, total=0))
    rows = []
    with ProcessPoolExecutor(max_workers=14, initializer=init) as pool:
        for old, row in zip(baseline, pool.map(stress.one, jobs)):
            assert all(old[k] == row[k] for k in ('id','kind','source','db','background','offset'))
            key = str(row['db']) if row['kind']=='public' else 'esc50'
            row.pop('site_alarm')
            row['baseline_alarm'] = old['alarm']
            counts[key]['total'] += 1
            counts[key]['baseline'] += old['alarm']
            counts[key]['clean'] += row['alarm']
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    print(dict(counts))
    Path('runs/clean_presence/clean_stress.json').write_text(json.dumps(
        dict(summary=counts, rows=rows), indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
