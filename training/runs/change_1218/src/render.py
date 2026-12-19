"""Matched, spatially rendered positives and controls. No training on public drone recordings."""
from pathlib import Path
import json,time,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.fft import rfft,irfft
import expand as ex
import any_scenarios as scenes
from expand import mix,base,road,speed,vehicle,machine,MACHINES,travel
from tuning5 import tuned
from spatial import FS,WIN,XY,INDEX
from fine import D,compute
KINDS=['car','bus','truck','motorcycle','equipment','recorded']
def render(mono,rng,c):
    # A channel-specific source response on all 128 mics and a weaker reflection.
    n=len(mono)
    f=np.fft.rfftfreq(n,1/FS)
    g=np.linspace(0,FS/2,257)
    def path():
        phi=rng.uniform(0,2*np.pi)
        offset=XY@np.array([np.cos(phi),np.sin(phi)])*rng.uniform(.05,.99)
        delay=offset/speed(c)+rng.normal(0,.000018,len(XY))
        a=10**(rng.normal(0,1.,len(XY))/20)
        steering=np.exp(-2j*np.pi*g[:,None]*delay)*a
        steering*=np.exp(1j*rng.normal(size=steering.shape)*np.minimum(g[:,None]/5000,.8))
        h=np.column_stack([steering.mean(1),steering[:,INDEX]])
        return np.stack([np.interp(f,g,col) for col in h.T]).astype('complex64')
    resp=path()
    if rng.random()<.78:
        delay=rng.uniform(.0015,.022)
        resp+=path()*np.exp(-2j*np.pi*f*delay).astype('complex64')[None,:]*rng.uniform(.1,.68)
    return irfft(resp*rfft(mono.astype('f'))[None,:],n=n,axis=-1).T.copy()
def make(i,split):
    test=split=='test'
    train=split=='train'
    n=WIN if train else 5*FS
    seed={'train':81100000,'val':68370000,'test':69370000}[split]+i
    rng=np.random.default_rng(seed)
    # Each vehicle covers the same test drone IDs with independent beds.
    kind=KINDS[i%6]
    event=i//6
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    site=rng.random()<.30 if train else event%2==0
    if site:
        sid='check_2'
        lo,hi={'train':(0,15),'val':(16,21),'test':(22,30)}[split]
        arr=[a[lo*FS:hi*FS] for a in road.site]
    else:
        sid=str(rng.choice(ex.holdout if test else base.bg_ids))
        arr=mix.clips[sid]
    start=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[start:start+n].astype('f') for a in arr]
    pool=np.flatnonzero(mix.folds==5) if test else base.esc if train else base.validation
    detail=kind
    if kind=='equipment':
        detail=MACHINES[event%len(MACHINES)]
        engine=machine(n,rng,detail,test)
    elif kind=='recorded':
        cats=['engine','car_horn','chainsaw']
        detail=cats[event%3]
        ids=pool[mix.cats[pool]==detail]
        idx=int(ids[(event//3)%len(ids)] if test else rng.choice(ids))
        engine=mix.crop(mix.bank[idx],n,rng)
    else:
        engine,_=vehicle(n,rng,kind,speed(c),test)
    if train and rng.random()<.15:engine=None
    extra=None
    if train and rng.random()<.63:
        cats=['engine','car_horn','chainsaw','train','hand_saw','siren','vacuum_cleaner','washing_machine','wind','rain','airplane','helicopter','traffic']
        category=rng.choice(cats)
        ids=pool[mix.cats[pool]==category]
        idx=int(rng.choice(ids if len(ids) and rng.random()<.85 else pool))
        extra=mix.crop(mix.bank[idx],n,rng)
        extra_db=rng.uniform(-12,10)
    
    wind=rng.uniform(-16,5) if rng.random()<.5 else None
    db=float(rng.uniform(-5,12))
    beds=[]
    for a in bg:
        y=a.copy()
        if wind is not None:
            v=mix.wind(n,rng)
            y+=v*(mix.rms(a)/mix.rms(v)*10**(wind/20))
        if engine is not None:
            e=render(engine,rng,c)
            y+=e*(mix.rms(a)/mix.rms(e)*10**((db+rng.uniform(-2,2))/20))
        if extra is not None:
            e=render(extra,rng,c)
            y+=e*(mix.rms(a)/mix.rms(e)*10**((extra_db+rng.uniform(-3,3))/20))
        beds.append(y)
    count=1 if test else int(rng.choice([1,2,3],p=[.73,.2,.07]))
    sources=[np.zeros_like(a) for a in bg]
    for k in range(count):
        if train and rng.random()<.29:
            sid2=str(rng.choice(base.real_ids))
            data=mix.clips[sid2]
            j=rng.integers(0,min(map(len,data))-n+1)
            parts=[a[j:j+n].astype('f') for a in data]
        else:
            mono=scenes.public[event][1] if test else tuned(n,rng,not train)[0]
            parts=[render(mono,rng,c) for _ in bg]
        for a,z in zip(sources,parts):
            a+=z/max(mix.rms(z),1e-6)
    distance=int(rng.choice([50,100,200,350,500]))
    # Specify received SNR explicitly. Path loss colors the spectrum. This is no range test.
    src=[travel(s,distance,c,rh) for s in sources]
    levels=[float(rng.uniform(-16,-5)),float(rng.uniform(-5,7))] if train else [-10.,0.,10.]
    variants=[beds]
    norm=np.sqrt(np.mean([mix.rms(b)**2 for b in beds])/np.mean([mix.rms(a)**2 for a in src]))
    for level in levels:variants.append([b+z*(norm*10**(level/20)) for b,z in zip(beds,src)])
    gain=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    rows=[compute([a*gain for a in row]) for row in variants]
    assert all(v['valid'].all() for v in rows)
    params=dict(seed=seed,kind=kind,detail=detail,event=event,site=site,sid=sid,levels=levels,engine=engine is not None,count=count,temp=c,rh=rh)
    return params,{k:np.stack([r[k] for r in rows]) for k in rows[0]}
def block(task):
    split,j,size=task
    p=D/'cache'/f'{split}_{j:04}.npz'
    if p.exists():return task
    rows=[make(j*size+k,split) for k in range(size)]
    with p.with_suffix('.tmp').open('wb') as f:
        np.savez(f,meta=json.dumps([r[0] for r in rows]),**{k:np.stack([r[1][k] for r in rows]) for k in rows[0][1]})
    p.with_suffix('.tmp').replace(p)
    return task
