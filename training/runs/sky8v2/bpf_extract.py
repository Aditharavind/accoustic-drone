"""Pair harmonic track summaries with existing, time-aligned acoustic model inputs."""
import json,os,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'app'))
from bpf import sequence,contrast

ROOT=Path('runs/sky8v2')
OUT=ROOT/'bpf84'
def pair(src):
    rel=src.relative_to(OUT/'spectra')
    target=OUT/'paired'/rel
    if target.is_file():return
    scores=ROOT/('field400' if rel.parts[0]=='confirm' else '')/rel
    with np.load(scores,allow_pickle=False) as data,np.load(src,allow_pickle=False) as spectra:
        z=data['z']
        m=json.loads(str(data['meta']))
        if 'meta' in spectra:assert json.loads(str(spectra['meta']))==m
        else:assert m['seed']==dict(train=9130000,val=9140000,test=9150000)[src.stem.split('_')[0]]+int(src.stem.split('_')[1])
        x=np.stack([sequence(s) for s in spectra['z']])
        assert z.shape[:2]==x.shape[:2] and np.isfinite(x).all()
    with target.with_suffix('.tmp').open('wb') as stream:np.savez(stream,z=z,x=x,meta=json.dumps(m))
    target.with_suffix('.tmp').replace(target)

def archived(name):
    if name.startswith('20261207_line__'):
        from generate_hybrid import g
        paths=[Path('features/cache')/name/(k+'.npy') for k in g.bank.BOARDS]
    elif name=='check_2':
        from generate_hybrid import g
        paths=[Path('runs/traffic_1218/data')/(k+'.npy') for k in g.bank.BOARDS]
    else:
        paths=[Path('runs/clean_presence/cache')/f'{name}_{i}.npy' for i in range(3)]
    begin={'R001':33,'check_2':22}.get(name,0)*16000
    a=[np.load(p,mmap_mode='r')[begin:] for p in paths]
    n=min(map(len,a))
    return name,sequence(contrast([v[:n] for v in a]))

if __name__=='__main__':
    for part in ('hybrid','field400','confirm'):(OUT/'paired'/part).mkdir(exist_ok=True,parents=True)
    jobs=sorted((OUT/'spectra').glob('*/*.npz'))
    with ProcessPoolExecutor(int(os.getenv('SKY_JOBS','32')),mp_context=mp.get_context('fork')) as pool:
        for i,_ in enumerate(pool.map(pair,jobs,chunksize=3)):
            if i%100==0:print(i,len(jobs),flush=True)
    import generate_hybrid
    with np.load(ROOT/'hybrid'/'recorded_scores.npz',allow_pickle=False) as raw:
        with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
            recordings=dict(pool.map(archived,raw.files))
        assert all(len(recordings[k])==len(raw[k]) for k in raw.files)
    np.savez(OUT/'replays.npz',**recordings)
    print('Complete',len(jobs),len(recordings))
