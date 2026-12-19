"""Repeat 24 public drone events across weather conditions on identical seeds."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import any_scenarios as scenes
import traffic_testset as test
import climate_mix as cm
from climate_mix import mix,FS,D
WEATHER=[(-10,60),(10,60),(25,60),(45,60),(25,15),(25,95)]
LEVELS=[(100,10),(100,20),(100,30),(500,30)]
def case(i):
    dest=D/'heldout'/f'{i:03d}.npz'
    if dest.exists():return i
    k=i%24
    real=i>=len(WEATHER)*24
    c,rh=WEATHER[i//24] if not real else (25,60)
    sound=cm.speed(c)
    rng=np.random.default_rng(77593000+k+100*real)
    if k%4<2:
        start=rng.integers(22*FS,25*FS)
        bg=[a[start:start+5*FS].astype('f') for a in cm.road.site]
        sid='check_2'
    else:sid,start,bg=scenes.background(rng)
    if real:
        idx=np.flatnonzero((mix.folds==5)&np.isin(mix.cats,['engine','chainsaw','hand_saw']))[k]
        kind=str(mix.cats[idx])
        raw=mix.crop(mix.bank[idx],5*FS,rng)
    else:
        kind=cm.MACHINES[(k+k//6)%6]
        raw=cm.machine(5*FS,rng,kind,True)
    dr=scenes.public[k][1]
    level=rng.uniform(2,16)
    distance=rng.uniform(10,50)
    beds=[];sources=[]
    for arr in bg:
        m=cm.paths(raw,rng,sound)
        b=arr+cm.travel(m,distance,c,rh)*(mix.rms(arr)/mix.rms(m)*10**(level/20))
        beds.append(b)
        src=cm.paths(dr,rng,sound)
        sources.append(src*(mix.rms(b)/mix.rms(src)))
    variants=[beds]
    snr=[]
    for meters,db in LEVELS:
        signals=[cm.travel(a,meters,c,rh)*10**(db/20) for a in sources]
        snr.append(float(10*np.log10(sum(mix.rms(a)**2 for a in signals)/sum(mix.rms(a)**2 for a in beds))))
        variants.append([a+y for a,y in zip(beds,signals)])
    gain=min(1.,30000/max(np.abs(a).max() for v in variants for a in v))
    rows=[test.extract([a*gain for a in v]) for v in variants]
    meta=dict(temp=c,rh=rh,source=k,background=sid,real_tool=real,kind=kind,levels=LEVELS,snr=snr)
    with dest.with_suffix('.reverse').open('wb') as f:
        np.savez(f,meta=json.dumps(meta),**{key:np.stack([r[key] for r in rows]) for key in rows[0]})
    dest.with_suffix('.reverse').replace(dest)
    return i
if __name__=='__main__':
    (D/'heldout').mkdir(exist_ok=True)
    cm.prepare()
    scenes.prepare()
    with ProcessPoolExecutor(20,initializer=test.init) as pool:
        for i in pool.map(case,range(167,95,-1)):print(i+1,flush=True)
