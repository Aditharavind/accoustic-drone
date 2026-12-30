"""Re-render the original matched seeds. Cache only per-plate spectral contrasts."""
import sys,os,multiprocessing as mp,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import field_scenes as f
import generate_hybrid as g
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'app'))
from bpf import contrast

OUT=g.D.parent/'bpf84'
def render(job):
    folder,key,i=job
    path=OUT/'spectra'/folder/f'{key}_{i:04}.npz'
    if path.exists():return
    if folder=='hybrid':
        variants=g.make(key,i,keep=True)
        z=np.stack([contrast(a) for a in variants])
        with path.with_suffix('.tmp').open('wb') as stream:np.savez(stream,z=z)
        path.with_suffix('.tmp').replace(path)
    else:
        f.OUT=path.parent
        f.scene((key,i))

if __name__=='__main__':
    g.prepare()
    f.generator=[np.load(f'runs/clean_presence/cache/R001_{i}.npy',mmap_mode='r') for i in range(3)]
    # field_scenes.scene uses this callback after rendering each variant.
    g.seq=contrast
    jobs=[]
    for folder,groups in [('hybrid',g.counts),('field400',f.SIZES),('confirm',dict(generator=120,range400=120))]:
        (OUT/'spectra'/folder).mkdir(exist_ok=True,parents=True)
        for key,n in groups.items():
            jobs.extend((folder,key,i+(240 if folder=='confirm' else 0)) for i in range(n))
    with ProcessPoolExecutor(int(os.getenv('SKY_JOBS','32')),mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(render,jobs)):
            if i%100==0:print(i,len(jobs),flush=True)
    print('Complete',len(jobs))
