"""Rebuild fine spectral measurements only on continuous healthy input."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from recording import load_session
from fine import D,extract
def pack(p):
    with np.load(p) as f:m=f['valid']
    if not len(m) or '_segment' in p.stem:return p.stem,0
    a=load_session(Path('field_recordings_20261218')/p.stem[6:])
    fine=extract(a,m)
    np.savez(D/'cache'/p.name,fine=fine.astype('e'),valid=m)
    return p.stem,len(m)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for j in as_completed([pool.submit(pack,p) for p in Path('runs/kalman_1218/cache').glob('field_*.npz')]):print(j.result())
