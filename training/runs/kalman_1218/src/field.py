from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from recording import load_session
from spatial import D,compute
def extract(p):
    target=D/'cache'/('field_'+p.name+'.npz')
    if target.exists():return p.name
    arrays=load_session(p)
    v=compute(arrays)
    with target.with_suffix('.tmp').open('wb') as f:np.savez(f,**v)
    target.with_suffix('.tmp').replace(target)
    return p.name,len(v['valid'])
if __name__=='__main__':
    paths=sorted(Path('field_recordings_20261218').glob('raw*'))
    with ProcessPoolExecutor(7) as pool:
        jobs={pool.submit(extract,p):p for p in paths}
        for job in as_completed(jobs):
            try:print(job.result())
            except Exception as e:print(jobs[job],repr(e))
