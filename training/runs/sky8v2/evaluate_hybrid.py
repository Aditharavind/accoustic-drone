"""Compare the frozen stack with the released reference on field replays and generators."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import torch
import numpy as np
import generate_hybrid as g
from hybrid import features,support
from train_hybrid import peak
D=g.D

def evaluate(job):
    key,files,part=job
    a=[np.load(f,mmap_mode='r',allow_pickle=False) for f in files]
    n=min(map(len,a))
    begin,end=part
    n=min(n,(end*16000) if end is not None else n)
    # Keep batches small, then evaluate one continuous stream to preserve filter state.
    arr=[v[int(begin*16000):n] for v in a]
    rows=g.seq(arr)
    return key,rows

if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=[]
    for f in sorted(Path('features/cache').glob('20261207_line__*')):
        jobs.append((f.name,[f/(k+'.npy') for k in g.g.bank.BOARDS],(0,None)))
    for sid in ['R001','R004','R008','R009','R010','R012']:
        jobs.append((sid,[f'runs/clean_presence/cache/{sid}_{j}.npy' for j in range(3)],(33 if sid=='R001' else 0,None)))
    jobs.append(('check_2',[f'runs/traffic_1218/data/{k}.npy' for k in g.g.bank.BOARDS],(22,None)))
    with ProcessPoolExecutor(9,initializer=g.init) as pool:
        result=dict(pool.map(evaluate,jobs))
    np.savez(D/'recorded_scores.npz',**result)
    print('Scored',len(result))
