from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from pathlib import Path
import json,time
from any_mix import CACHE,SPLIT,BOARDS
from night_mix import NEW
from spatial import D,compute,WIN,HOP

def render(sid):
    p=D/'cache'/('real_'+sid+'.npz')
    if p.exists():return sid
    if sid.startswith('R'):paths=[Path('runs/clean_presence/cache')/f'{sid}_{j}.npy' for j in range(3)]
    elif sid=='check_2':paths=[Path('runs/traffic_1218/data')/(k+'.npy') for k in BOARDS]
    else:paths=[CACHE/sid/(k+'.npy') for k in BOARDS]
    a=[np.load(v,mmap_mode='r') for v in paths]
    n=min(map(len,a))
    v=compute([b[:n].astype('f') for b in a])
    with p.with_suffix('.tmp').open('wb') as f:np.savez(f,**v)
    p.with_suffix('.tmp').replace(p)
    return sid,len(v['valid'])
if __name__=='__main__':
    items=SPLIT['train']+SPLIT['test']+SPLIT['calibration']+NEW+['R001','R004','R008','R009','R010','R012','check_2']
    start=time.monotonic()
    with ProcessPoolExecutor(20) as pool:
        jobs=[pool.submit(render,s) for s in set(items)]
        for j in as_completed(jobs):print(j.result(),round(time.monotonic()-start,1),flush=True)
