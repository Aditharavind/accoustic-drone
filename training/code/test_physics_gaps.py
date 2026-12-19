"""Evaluate a controlled packet-loss challenge separately from ambiguous Dec 14 clips."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch,numpy as np
from skyear.physics_ensemble import PhysicsEnsemble
from physics_mix import ROOT
from any_mix import SPLIT,BOARDS,CACHE


def interpolate(x):
    mask=(x[:,1:]==0).all(1)
    out=x.astype('f')
    idx=np.flatnonzero(mask)
    if not len(idx) or mask.all():
        return out
    good=np.flatnonzero(~mask)
    for j in range(9):
        out[idx,j]=np.interp(idx,good,out[good,j])
    return out


def init():
    global model
    torch.set_num_threads(1)
    model=PhysicsEnsemble(json.loads((ROOT/'config.json').read_text()))


def test(job):
    name,paths=job
    n=16000*10
    arr=[np.load(p,mmap_mode='r')[:n].astype('f') for p in paths]
    def evaluate(a):
        rows=list(model.replay(a))
        return [sum(r['alarm'] for r in rows),len(rows),round(float(np.nanmedian([r.get('score') for r in rows if r.get('score') is not None])),2)]
    if name.startswith('dec14'):
        return name,evaluate(arr),evaluate([interpolate(x) for x in arr])
    rng=np.random.default_rng(6784)
    mixed=[]
    for x in arr:
        ix=rng.choice(len(x)//16,size=round(.06*len(x)/16),replace=False)
        corrupted=x.copy()
        corrupted.reshape(-1,16,9)[ix]=0
        mixed.append(corrupted)
    return name,evaluate(arr),evaluate(mixed),evaluate([interpolate(x) for x in mixed])


if __name__=='__main__':
    jobs=[(s,[CACHE/s/(a+'.npy') for a in BOARDS]) for s in SPLIT['test']]
    jobs+=[(s,[Path('runs/clean_presence/cache')/f'{s}_{j}.npy' for j in range(3)]) for s in ('R001','R004','R009','R012')]
    for p in sorted((ROOT/'additional').glob('*.npz')):
        name=json.loads(str(np.load(p)['info']))['folder'].split('/')[-1]
        if name[:4] not in ('0001','0002','0007','0008','0012'):
            continue
        jobs.append(('dec14_'+name,[p.parent/f'{p.stem}_{i}.npy' for i in range(3)]))
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for result in pool.map(test,jobs):
            print(result,flush=True)
