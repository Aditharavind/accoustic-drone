"""Held-out paired range scenarios and the matching five-second supervisor stress set."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

import any_mix as mix
import stress_presence as stress
from any_cache import compute
from skyear.presence import FS
from skyear.noise import DIFFUSE

L = FS*5
OUT = mix.OUT
DISTANCES = (100,200,350,500)
REFERENCES = (10,20,30)


def prepare():
    global public,bg_ids
    mix.init()
    public = [(label,stress.loudest(clip)) for label,clips in stress.collect('data_public').items() for clip in clips]
    bg_ids = sorted(s for s in mix.SPLIT['test'] if '__background__' in s)
    assert len(public)==24 and len(bg_ids)==4


def background(rng):
    sid = str(rng.choice(bg_ids))
    start = int(rng.integers(0,min(map(len,mix.clips[sid]))-L+1))
    return sid,start,[a[start:start+L].astype('f') for a in mix.clips[sid]]


def store(rows,filename):
    meta = [r[0] for r in rows]
    np.savez(OUT/'scenes'/filename,meta=json.dumps(meta),**{
        k:np.stack([r[1][k] for r in rows]) for k in rows[0][1]})


def range_job(i):
    rng = np.random.default_rng(571100+i)
    sid,start,bg = background(rng)
    # Same three distinct public events across all levels. The single case uses the first only.
    ids = [i,(i+7)%len(public),(i+13)%len(public)]
    sources = [[mix.paths(public[j][1],rng) for _ in bg] for j in ids]
    # One reference across all plates. Use an identical digital gain on every scene.
    level = np.sqrt(np.mean([mix.rms(a)**2 for a in bg]))
    for source in sources:
        scale = level/np.sqrt(np.mean([mix.rms(a)**2 for a in source]))
        for a in source:
            a *= scale
    noise_id = int(rng.choice(np.flatnonzero(mix.folds==5)))
    beds = [bg,[mix.bed(a,noise_id,rng,0.,0.) for a in bg]]
    rows = []
    meta = dict(event=i,background=sid,start=start)
    for b,bed in enumerate(beds):
        rows.append((dict(meta,noise=noise_id if b else None,count=0),compute([a*.1 for a in bed])))
    for distance in DISTANCES:
        moved = [[mix.propagate(a,distance) for a in src] for src in sources]
        for count in (1,3):
            total = np.sum(moved[:count],axis=0)
            for ref_db in REFERENCES:
                added = total*10**(ref_db/20)
                for b,bed in enumerate(beds):
                    arrays = [(x+y)*.1 for x,y in zip(bed,added)]
                    ratio = np.mean([mix.rms(a)**2 for a in added])/np.mean([mix.rms(a)**2 for a in bed])
                    info = dict(meta,noise=noise_id if b else None,count=count,events=ids[:count],
                                sources=[public[j][0] for j in ids[:count]],meters=distance,
                                reference_db=ref_db,mix_db=float(10*np.log10(ratio)))
                    rows.append((info,compute(arrays)))
    store(rows,f'range_{i:02d}.npz')
    return i


def stress_job(j):
    if j < 72:
        i = (j//3)*3
        name,x = public[j//3]
        db = (10,0,-10)[j%3]
    else:
        ix = int(np.flatnonzero(mix.folds==5)[j-72])
        i = 1000+ix
        name,x,db = str(mix.cats[ix]),mix.bank[ix].astype('f'),0
    rng = np.random.default_rng(7300+i)
    torch.manual_seed(7300+i)
    sid,start,bg = background(rng)
    if name in DIFFUSE:
        samples = np.stack([np.roll(x,rng.integers(L)) for _ in range(24)]).reshape(3,8,L)
        src = np.concatenate([samples.mean(1,keepdims=True)*(8./128)**.5,samples],axis=1)
    else:
        src = stress.render_array(torch.from_numpy(np.tile(x,(3,1))),max_dist_m=5.01,realism=stress.NEAR).numpy()
    arrays = [a+s.T*(mix.rms(a)/mix.rms(s.T))*10**(db/20) for a,s in zip(bg,src)]
    row = dict(id=i,source=name,db=db,background=sid,offset=start)
    store([(row,compute(arrays))],f'stress_{j:03d}.npz')
    return j


if __name__=='__main__':
    prepare()
    (OUT/'scenes').mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        for j in pool.map(stress_job,range(472)):
            if j%50==0:
                print('stress',j,flush=True)
        for i in pool.map(range_job,range(24)):
            print('range',i,flush=True)
