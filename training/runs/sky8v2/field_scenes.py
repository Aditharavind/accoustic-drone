"""Generate matched trials for motor interference and fixed source levels at 400 m."""
import json, os, sys, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import generate_hybrid as g

OUT=g.D.parent/'field400'
SIZES={'train':1200,'val':320,'generator':240,'range400':240}
FS=g.FS

def scene(job):
    split,i=job
    path=OUT/f'{split}_{i:04}.npz'
    if path.exists():return
    seed=38000000+10000*list(SIZES).index(split)+i
    rng=np.random.default_rng(seed)
    test=split in ('generator','range400')
    # Background includes the normal road, phone, construction and ambient conditions.
    bed=g.make('test' if test else split,4000+i,keep=True)[0]
    n=len(bed[0])
    start=0 if n==5*FS else 3
    m=n-start*FS
    temp=float(rng.uniform(10,50))
    rh=float(rng.uniform(15,95))
    def rms(plates):
        return max(1.e-6,np.mean([g.g.bank.rms(x.astype('f',copy=False))**2 for x in plates])**.5)
    def render(x):
        return [g.render(x,rng,temp) for _ in bed]
    def add(a,b,db):
        gain=rms(a)/rms(b)*10**(db/20)
        for x,y in zip(a,b):x+=y*gain
    if split=='generator' or (split=='train' and i%3==0):
        # The training slice ends at 30 s. The generator evaluation starts at 33 s.
        pos=int(rng.integers(33*FS if test else 0,(min(map(len,generator)) if test else 30*FS)-n))
        add(bed,[x[pos:pos+n].astype('f') for x in generator],rng.uniform(0,19))
    elif split!='range400':
        engine=g.lengthen(g.g.stationary_motor(rng,split!='train'),n)
        add(bed,render(engine),rng.uniform(0,20))
    if test:
        wave=g.pub[(i//10)%24]
        offset=int(rng.uniform(.08,.92)*(len(wave)-m))
        src=wave[offset:offset+m]
    else:
        src=g.g.tuned(m,rng,split!='train')[0]
    plates=render(src)
    dist=400 if split=='range400' else int(rng.choice([50,100,200,300,400]))
    ref=rms(bed)/rms(plates)
    atten=[g.travel(x,dist,temp,rh) for x in plates]
    fixed=split=='range400' or (split=='train' and i%4==0)
    levels=[20,30] if fixed else [-10,0]
    scale=ref if fixed else rms(bed)/rms(atten)
    variants=[bed]
    for db in levels:
        arr=[a.copy() for a in bed]
        for a,b in zip(arr,atten):a[-m:]+=b*scale*10**(db/20)
        variants.append(arr)
    gain=min(1.,29000/max(float(abs(a).max()) for row in variants for a in row))
    assert np.isfinite(gain) and gain>0
    z=np.stack([g.seq([np.rint(a*gain).astype('f') for a in row]) for row in variants])
    meta=dict(seed=seed,start=start,temperature=temp,rh=rh,path_m=dist,levels=levels,fixed_source=fixed)
    with path.with_suffix('.tmp').open('wb') as f:np.savez(f,z=z,meta=json.dumps(meta))
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    confirm='--confirm' in sys.argv
    if confirm:OUT=OUT/'confirm'
    OUT.mkdir(exist_ok=True,parents=True)
    g.prepare()
    generator=[np.load(f'runs/clean_presence/cache/R001_{i}.npy',mmap_mode='r') for i in range(3)]
    jobs=[(s,i) for s,n in SIZES.items() for i in range(n)]
    if confirm:
        jobs=[(s,i) for s in ('range400','generator') for i in range(240,360)]
    with ProcessPoolExecutor(int(os.getenv('SKY_JOBS','18')),mp_context=mp.get_context('fork'),initializer=g.init) as pool:
        for i,_ in enumerate(pool.map(scene,jobs)):
            if i%100==0:print(i,flush=True)
    if not confirm:(OUT/'complete.json').write_text(json.dumps(SIZES))
