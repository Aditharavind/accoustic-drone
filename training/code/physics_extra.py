"""Cache original model evidence for verified downloads. Keep their labels unverified."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch,json
from skyear.hybrid import Hybrid
from physics_mix import ROOT

def init():
    global detector
    torch.set_num_threads(1)
    detector=Hybrid(json.loads(Path('runs/clean_presence/config.json').read_text()))

def one(p):
    dst=ROOT/'extra_scores'/p.name
    if dst.exists():
        return p.stem
    paths=[p.parent/f'{p.stem}_{j}.npy' for j in range(3)]
    raw,valid,lost=detector.score([np.load(a,mmap_mode='r') if a.exists() else None for a in paths])
    with np.load(p) as f:
        assert np.array_equal(valid,f['valid'])
    tmp=dst.with_suffix('.part')
    with tmp.open('wb') as handle:
        np.savez(handle,raw=raw)
    tmp.replace(dst)
    return p.stem

if __name__=='__main__':
    (ROOT/'extra_scores').mkdir(exist_ok=True)
    files=sorted((ROOT/'additional').glob('*.npz'),key=lambda p:-p.stat().st_size)
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for key in pool.map(one,files):
            print(key,flush=True)
