"""Render actual continuous five-second sound scenes. No concatenation of unrelated groups."""
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from expand import FS,WIN,mix,road,base,features,paths,vehicle,travel,MACHINES,speed,machine
from tuning5 import tuned
from skyear.presence import HOP
import expand
D=Path('runs/temporal_1218')
N=5*FS
OFFSETS=list(range(0,N-WIN+1,HOP))
def generator_noise(rng):
    hz=float(rng.choice([20.8,25.,30.,50.,60.,100.])*rng.uniform(.96,1.04))
    t=np.arange(N,dtype='f')/FS
    phase=2*np.pi*hz*t+.1*np.sin(5*t)
    mono=sum(rng.uniform(.04,1.)*np.sin(k*phase+rng.uniform(0,6.28)) for k in rng.choice(np.arange(1,26),size=10,replace=False))
    return mix.paths(mono,rng)
def group(i,val):
    test=i<500
    seed=182640000+i
    rng=np.random.default_rng(seed)
    c=float(rng.uniform(-10,45))
    rh=float(rng.uniform(15,95))
    sound=speed(c)
    sid='check_2' if rng.random()<.25 else str(rng.choice(holdout if test else base.bg_ids))
    bg=(road.site if sid=='check_2' else mix.clips[sid])[rng.integers(3)]
    if sid=='check_2':bg=bg[22*FS:] if test else bg[16*FS:21*FS] if val else bg[:15*FS]
    bg=mix.crop(bg,N,rng)
    pool=np.flatnonzero(mix.folds==5) if test else base.validation if val else base.esc
    if rng.random()<.42:pool=pool[tools[pool]]
    idx=int(rng.choice(pool)) if rng.random()<.62 else None
    wind=rng.uniform(-16,9) if rng.random()<.58 else None
    bed=mix.bed(bg,idx,rng,rng.uniform(-13,10),wind)
    kind='none'
    vehicle_kind='none'
    if rng.random()<.65:
        kind=str(rng.choice(MACHINES))
        raw=machine(N,rng,kind,novel=test)
        v=paths(raw,rng,sound)
        ref=rng.uniform(-9,19)
        bed+=travel(v,rng.uniform(10,95),c,rh)*(mix.rms(bg)/mix.rms(v)*10**(ref/20))
    if rng.random()<.56:
        vehicle_kind=str(rng.choice(list(road.VEHICLES)))
        v=paths(vehicle(N,rng,vehicle_kind,sound,unseen=test)[0],rng,sound)
        bed+=v*(mix.rms(bg)/mix.rms(v)*10**(rng.uniform(-12,10)/20))
    motor=rng.random()<.16
    if motor:
        gen=generator_noise(rng)
        bed+=gen*(mix.rms(bg)/mix.rms(gen)*10**(rng.uniform(-15,7)/20))
    sources=[]
    tuning=[]
    total=np.zeros_like(bg)
    for j in range(int(rng.choice([1,2,3,4],p=[.62,.23,.11,.04]))):
        if not val and rng.random()<.22:
            key=str(rng.choice(base.real_ids))
            tuning.append("recorded")
            src=mix.crop(mix.clips[key][rng.integers(3)],N,rng)
        else:
            mono,key,params=tuned(N,rng,val)
            tuning.append(params["profile"])
            src=paths(mono,rng,sound)
        total+=src*(mix.rms(bg)/mix.rms(src)*10**(rng.uniform(5,37)/20))
        sources.append(key)
    near=int(rng.integers(10,70))
    far=500 if rng.random()<.30 else int(rng.integers(80,500))
    a=travel(total,far,c,rh)
    b=travel(total,near,c,rh)
    levels=[float(20*np.log10(mix.rms(z)/mix.rms(bed))) for z in (a,b)]
    # Vary onset and release. All variants share an identical envelope and background.
    start=float(rng.uniform(.4,2.1)) if rng.random()<.31 else 0.
    end=float(rng.uniform(2.9,4.6)) if rng.random()<.26 else 5.
    tt=np.arange(N,dtype='f')/FS
    env=np.minimum(np.clip((tt-start)*6,0,1) if start else np.ones(N,'f'),
                   np.clip((end-tt)*6,0,1) if end<5 else np.ones(N,'f'))
    active=np.stack([env[i:i+WIN] for i in OFFSETS]).mean(1)
    audio=[bed,bed+a*env[:,None],bed+b*env[:,None]]
    gain=min(1,30000/max(np.abs(z).max() for z in audio))
    return np.stack([[features(z[i:i+WIN]*gain) for i in OFFSETS] for z in audio]),dict(active=active.tolist(),start=start,end=end,seed=seed,temperature_c=c,rh_pct=rh,machine=kind,vehicle=vehicle_kind,wind_db=wind,background=sid,noise=idx,near=near,far=far,snr=levels,sources=sources,tuning=tuning,motor=motor)

def block(j):
    dest=D/'blocks'/f'{j:03}.npz'
    if dest.exists():return j
    rows=[group(i,j<40) for i in range(j*25,(j+1)*25)]
    x=np.stack([r[0] for r in rows])
    assert x.shape==(25,3,7,126) and np.isfinite(x).all()
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f,x=x,meta=json.dumps([r[1] for r in rows]))
    dest.with_suffix('.tmp').replace(dest)
    return j
if __name__=='__main__':
    expand.prepare()
    holdout,tools=expand.holdout,expand.tools
    start=time.monotonic()
    with ProcessPoolExecutor(48) as pool:
        jobs=[pool.submit(block,j) for j in range(200)]
        for num,f in enumerate(as_completed(jobs),1):
            print(num,200,f.result(),round(time.monotonic()-start,1),flush=True)
