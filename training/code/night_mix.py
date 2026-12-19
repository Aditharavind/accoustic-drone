"""Deterministic matched no-drone / distant / near scenes for presence ranking."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from scipy.fft import rfft,irfft
from night_tuning import tuned
import any_mix as mix
from skyear.any_drone import features,propagate
from skyear.presence import WIN,FS

ROOT = Path('runs/night_1218')
NEW = ['R002','R003','R005','R011']
BLOCKS = 1024
SIZE = 250
VAL_BLOCKS = 8
SEED = 18312000


def prepare():
    global bg_ids,real_ids,esc,validation
    mix.init()
    for sid in NEW:
        mix.clips[sid]=[np.load(f'runs/clean_presence/cache/{sid}_{i}.npy',mmap_mode='r') for i in range(3)]
    bg_ids=[s for s in mix.SPLIT['train'] if '__background__' in s]
    real_ids=[s for s in mix.SPLIT['train'] if '__drone__' in s]+NEW
    esc=np.flatnonzero(mix.folds<=3)
    validation=np.flatnonzero(mix.folds==4)


def motor(rng):
    # Stationary and slowly drifting mechanical tones also occur without drones.
    hz = rng.choice([20.8,25.,30.,50.,60.,100.])*rng.uniform(.96,1.04)
    t = np.arange(WIN,dtype='f')/FS
    ph=2*np.pi*hz*t+rng.uniform(0,.15)*np.sin(t*5)
    orders=rng.choice(np.arange(1,26),size=10,replace=False)
    mono=sum(rng.uniform(.05,1)*np.sin(k*ph+rng.uniform(0,6.28)) for k in orders)
    return mix.paths(mono,rng)


def source(rng,val):
    if not val and rng.random()<.21:
        sid=str(rng.choice(real_ids if rng.random()<.60 else NEW))
        return mix.crop(mix.clips[sid][rng.integers(3)],WIN,rng),sid,dict(profile="recorded")
    mono,key,params=tuned(WIN,rng,val)
    return mix.paths(mono,rng),key,params


def triplet(i,val):
    rng=np.random.default_rng(SEED+i)
    sid=str(rng.choice(bg_ids))
    bg=mix.crop(mix.clips[sid][rng.integers(3)],WIN,rng)
    noise=int(rng.choice(validation if val else esc)) if val or rng.random()<.80 else None
    wind=rng.uniform(-15,12) if rng.random()<.60 else None
    sound_db=rng.uniform(-15,12)
    bed=mix.bed(bg,noise,rng,sound_db,wind)
    machine=rng.random()<.20
    if machine:
        m=motor(rng)
        bed+=m*(mix.rms(bg)/mix.rms(m)*10**(rng.uniform(-12,6)/20))
    count=int(rng.choice([1,2,3,4],p=[.55,.25,.15,.05]))
    # The same sources and bed at two propagation distances, without re-normalizing after loss.
    near=int(rng.choice([10,20,40,60,80,100]))
    far=int(rng.choice([150,200,300,350,400,450,500,500,500,500,500,500]))
    sources=[]
    tuning=[]
    combined=np.zeros_like(bg)
    for _ in range(count):
        v,key,params=source(rng,val)
        level=rng.uniform(12,33) if rng.random()<.85 else rng.uniform(4,38)
        tuning.append(dict(params,reference_db=level))
        combined+=v*(mix.rms(bg)/mix.rms(v)*10**(level/20))
        sources.append(key)
    a=propagate(combined,far)
    b=propagate(combined,near)
    levels=[float(20*np.log10(mix.rms(v)/mix.rms(bed))) for v in (a,b)]
    audio=[bed,bed+a,bed+b]
    gain=min(1.,30000/max(np.abs(v).max() for v in audio))
    return np.stack([features(v*gain) for v in audio]),dict(seed=SEED+i,background=sid,
        noise=noise,noise_db=sound_db,wind=wind,machine=machine,near=near,far=far,
        snr=levels,sources=sources,tuning=tuning)


def make_block(j):
    dest=ROOT/'blocks'/f'{j:03d}.npz'
    if dest.is_file():
        return j
    rows=[triplet(j*SIZE+k,j<VAL_BLOCKS) for k in range(SIZE)]
    x=np.stack([r[0] for r in rows])
    assert x.shape==(SIZE,3,126) and np.isfinite(x).all()
    stage=dest.with_suffix('.part')
    with stage.open('wb') as f:
        np.savez(f,x=x,meta=json.dumps([r[1] for r in rows]))
    stage.replace(dest)
    return j


if __name__=='__main__':
    prepare()
    (ROOT/'blocks').mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(int(os.environ.get('MIX_WORKERS',18))) as pool:
        for j in pool.map(make_block,range(int(os.environ.get("NIGHT_BLOCKS",BLOCKS)))):
            print(j+1,BLOCKS,round(time.monotonic()-start,1),flush=True)
