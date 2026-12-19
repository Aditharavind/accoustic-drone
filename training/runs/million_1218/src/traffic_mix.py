"""Procedural road noise. Each paired control has the same vehicle, ambient and gain."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,json,time
import numpy as np
from scipy.fft import rfft,irfft
import night_mix as base
from night_tuning import tuned
from skyear.any_drone import features,propagate
import any_mix as mix
from skyear.presence import FS,WIN
D=Path('runs/traffic_1218')
VEHICLES={'car':(4,800,4600),'bus':(6,550,2200),'truck':(6,550,2400),'motorcycle':(2,1200,8000)}
def vehicle(n,rng,kind,unseen=False):
    # Approximate a four-stroke engine firing order, engine load, tire noise, braking and pass-by.
    cylinders,lo,hi=VEHICLES[kind]
    t=np.arange(n)/FS
    if unseen:cylinders={'car':3,'bus':4,'truck':8,'motorcycle':1}[kind]
    rpm=rng.uniform(lo,hi)
    speed=rng.uniform(4,27) if rng.random()>.2 else 0.
    closest=rng.uniform(3,30)
    x=speed*(t-rng.uniform(-.4,t[-1]+.4))
    d=np.hypot(x,closest)
    slope=rng.uniform(-.35,.48)
    rev=rpm*(1+slope*(t/t[-1]-.5)+.012*np.sin(2*np.pi*rng.uniform(2,6)*t))
    if rng.random()<.35:rev*=1-rng.uniform(.1,.35)*(.5+.5*np.tanh(15*(t-rng.uniform(.1,t[-1]))))
    freq=rev*cylinders/120/(1+x*speed/(343*d))
    phase=(np.cumsum(freq)*2*np.pi/FS).astype('f')
    sig=np.zeros(n,dtype='f')
    for h in [.5,1,1.5,2,3,4,5,6,7,8,10,12,14,17,20]:
        if h*freq.max()<7000:
            sig+=rng.uniform(.15,1.3)*h**(-.7)*np.sin(h*phase+rng.uniform(0,6.28))
    f=np.fft.rfftfreq(n,1/FS)
    def noise(center):
        w=rfft(rng.standard_normal(n,dtype='f'))
        y=irfft(w*((f/center)/(1+(f/center)**2.5)).astype('f'),n=n)
        return y/max(y.std(),1e-6)
    sig+=rng.uniform(.12,1.6)*noise(rng.uniform(300,1600)) + rng.uniform(.05,.6)*noise(95)
    if kind in ('bus','truck') and rng.random()<.5:
        dt=t-rng.uniform(.1,t[-1])
        sig+=1.6*noise(2800)*np.exp(-np.maximum(dt,0)*3)*(dt>0)
    sig*=closest/d
    return sig,dict(vehicle=kind,rpm=rpm,speed=speed,cylinders=cylinders)
def prepare():
    global site,road
    base.prepare()
    site=[np.load(D/'data'/(k+'.npy'),mmap_mode='r') for k in mix.BOARDS]
    road=np.isin(mix.cats,['engine','car_horn','siren','train','airplane'])
def group(i,val):
    rng=np.random.default_rng(55101300+i)
    use_site=rng.random()<.45
    sid='check_2' if use_site else str(rng.choice(base.bg_ids))
    arr=site if use_site else mix.clips[sid]
    b=arr[rng.integers(3)]
    # Split today's 30 s background into 0-15 s train, 16-21 s validation and 22-30 s test.
    if use_site:b=b[16*FS:21*FS] if val else b[:15*FS]
    bg=mix.crop(b,WIN,rng)
    choices=base.validation if val else base.esc
    if rng.random()<.48:choices=choices[road[choices]]
    idx=int(rng.choice(choices)) if rng.random()<.60 else None
    bed=mix.bed(bg,idx,rng,rng.uniform(-13,8),rng.uniform(-20,7) if rng.random()<.35 else None)
    desc=dict(vehicle='none')
    if rng.random()<.82:
        mono,desc=vehicle(WIN,rng,str(rng.choice(list(VEHICLES))))
        v=mix.paths(mono,rng)
        db=rng.uniform(-14,14)
        bed+=v*(mix.rms(bg)/mix.rms(v)*10**(db/20))
        desc['vehicle_db']=db
    sources=[]
    total=np.zeros_like(bg)
    for j in range(int(rng.choice([1,2,3],p=[.68,.23,.09]))):
        src,key,params=base.source(rng,val)
        ref=rng.uniform(12,34)
        total+=src*(mix.rms(bg)/mix.rms(src)*10**(ref/20))
        sources.append(key)
    far=int(rng.choice([100,200,300,400,500,500]))
    near=int(rng.choice([10,20,40,60]))
    a,b=propagate(total,far),propagate(total,near)
    snr=[float(20*np.log10(mix.rms(y)/mix.rms(bed))) for y in (a,b)]
    audio=[bed,bed+a,bed+b]
    scale=min(1.,30000/max(np.abs(y).max() for y in audio))
    return np.stack([features(y*scale) for y in audio]),dict(desc,background=sid,seed=i+55101300,noise=idx,near=near,far=far,snr=snr,sources=sources)
def block(j):
    dest=D/'blocks'/f'{j:03}.npz'
    if not dest.exists():
        pairs=[group(j*100+i,j<8) for i in range(100)]
        x=np.stack([p[0] for p in pairs])
        assert x.shape==(100,3,126) and np.isfinite(x).all()
        with dest.with_suffix('.part').open('wb') as f:np.savez(f,x=x,meta=json.dumps([p[1] for p in pairs]))
        dest.with_suffix('.part').replace(dest)
    return j
if __name__=='__main__':
    prepare()
    (D/'blocks').mkdir(exist_ok=True)
    t=time.monotonic()
    with ProcessPoolExecutor(20) as pool:
        for j in pool.map(block,range(88)):print(j+1,'/88',round(time.monotonic()-t,1),flush=True)
