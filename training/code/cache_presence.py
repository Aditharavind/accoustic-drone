"""Build compact per-array features from the read-only SkyEar cache."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from skyear.presence import extract
import numpy as np

ROOT = Path('features/cache')
OUT = Path('runs/supervisor/features')


def one(e):
    arrays = {a: extract(np.load(ROOT/e['id']/(a+'.npy'), mmap_mode='r')) for a in e['arrays']}
    length = max(len(v[0]) for v in arrays.values())
    feat = np.zeros((length, 3, next(iter(arrays.values()))[0].shape[1]), np.float32)
    valid = np.zeros((length, 3), bool)
    gaps = np.ones((length, 3))
    for j, name in enumerate(('A8', 'B2', 'C9')):
        if name in arrays:
            x, ok, drop = arrays[name]
            feat[:len(x), j], valid[:len(x), j], gaps[:len(x), j] = x, ok, drop
    np.savez(OUT/(e['id']+'.npz'), feat=feat, valid=valid, gaps=gaps)
    return e['id'], length, int(valid.sum()), round(gaps.max(), 4)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(one, json.loads((ROOT/'index.json').read_text())):
            print(*row, flush=True)
