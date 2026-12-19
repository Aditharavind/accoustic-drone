import time,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from fine import D,extract
from any_mix import BOARDS,CACHE
from pathlib import Path
def run(file):
    sid=file.stem[5:]
    p=D/'cache'/file.name
    if sid.startswith('R'):paths=[Path('runs/clean_presence/cache')/f'{sid}_{j}.npy' for j in range(3)]
    elif sid=='check_2':paths=[Path('runs/traffic_1218/data')/(k+'.npy') for k in BOARDS]
    else:paths=[CACHE/sid/(k+'.npy') for k in BOARDS]
    arrays=[np.load(v,mmap_mode='r') for v in paths]
    with np.load(file) as f:v=f['valid']
    y=extract(arrays,v)
    with p.with_suffix('.tmp').open('wb') as f:np.savez(f,fine=y.astype('e'),valid=v)
    p.with_suffix('.tmp').replace(p)
    return sid,len(y)
if __name__=='__main__':
    t=time.monotonic()
    files=list(Path('runs/kalman_1218/cache').glob('real_*.npz'))
    with ProcessPoolExecutor(14) as pool:
        for task in as_completed([pool.submit(run,x) for x in files]):
            print(task.result(),round(time.monotonic()-t,2))
