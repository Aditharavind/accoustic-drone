"""Create multi-plate training, calibration and test scenes for the fusion layer."""
import json,os,sys,time
from pathlib import Path
import numpy as np
import torch
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import generate_hard as g
from eval_public import collect
from engine import Detector,models,DecisionState
from robust_net import WhineMonitor
from hybrid import evidence,Changes,features
from render import render
from climate_paths import paths
from whine_features import FS,N
from expand import travel
D=Path('runs/sky8v2/hybrid')
counts={'train':1200,'val':400,'test':480}
def prepare():
    global pub,noise
    torch.set_num_threads(1)
    g.prepare()
    pub=[z for clips in collect('data_public').values() for z in clips]
    assert len(pub)==24
    for f in sorted(Path('features/cache').glob('20261207_line__background__*')):
        g.bank.clips[f.name]=[np.load(f/(a+'.npy'),mmap_mode='r') for a in g.bank.BOARDS]
    noise=[key for key in g.bank.clips if key.startswith('20261207_line__background__')]
    assert len(noise)==4
    g.bank.clips['generator']=[np.load(f'runs/clean_presence/cache/R001_{i}.npy',mmap_mode='r')[:30*FS] for i in range(3)]
    D.mkdir(exist_ok=True)
def init():
    global detector,whine,nets
    detector=Detector('baseline')
    whine=WhineMonitor(D.parent/'candidate_c')
    nets=models()
def seq(audio):
    obs=detector.obs(audio)
    ref=Changes(nets)
    whine.reset()
    state=DecisionState(detector.config)
    out=[];buf=[]
    for i in range(len(obs['valid'])):
        t=2+i*.5
        sample={k:a[i] for k,a in obs.items()}
        row=detector.update(state,t,sample)
        good=row['state']=='OK'
        v=state.interference
        veto=len(v)==3 and min(sorted(v)[1],v[-1]+1.)>detector.limit
        if good:
            change=ref.step(sample['fine'])
            arrays=[a[i*8000:i*8000+N] for a in audio]
            w=whine.update(arrays,t)['whine_score']
            buf.append(evidence(sample['pred'],row['score'],sample['margin'],w,change))
            data=features(buf)
        else:
            whine.reset();ref.reset();buf=[]
            data=np.zeros(17)
        out.append(np.r_[t,good,veto,row['alarm'],data])
    out=np.array(out)
    assert np.isfinite(out).all()
    return out
def lengthen(a,n):
    a=g.unit(a).copy()
    ramp=np.linspace(0,1,1600)
    a[:1600]*=ramp;a[-1600:]*=ramp[::-1]
    out=np.zeros(n+len(a),'f')
    for pos in range(0,n,len(a)-1600):out[pos:pos+len(a)]+=a
    return out[:n]
def make(key,i,keep=False):
    test=key=='test'
    seed=dict(train=9130000,val=9140000,test=9150000)[key]+i
    rng=np.random.default_rng(seed)
    kind=g.KINDS[i%10]
    early=(i//10)%2==0
    n=FS*(5 if early else 7)
    start=0 if early else 3
    m=n-start*FS
    temp=float(rng.uniform(10,50));rh=float(rng.uniform(15,95))
    bgid,ids,esc=g.splits[key]
    if test:bgid=noise+['check_2']
    if key=='train' and rng.random()<.12:bgid=['generator']
    use=str(rng.choice(bgid))
    def crop(a,size):
        j=int(rng.integers(0,min(map(len,a))-size+1))
        return [x[j:j+size].astype('f') for x in a]
    bed=crop(g.bank.clips[use],n)
    def rms(arr):
        return max(1e-6,np.mean([g.bank.rms(a)**2 for a in arr])**.5)
    def render3(y):
        plate=rng.random()<.55
        return [render(y,rng,temp) if plate else paths(y,rng,g.speed(temp)) for _ in range(3)]
    base=rms(bed)
    def mix(z,db):
        v=render3(z)
        for a,b in zip(bed,v):
            a+=b*(base/rms(v)*10**(db/20))
    if rng.random()<.55:
        y=g.bank.bank[int(rng.choice(esc))]
        mix(y if len(y)==n else lengthen(y,n),rng.uniform(-12,5))
    road=kind if kind!='mixed' else str(rng.choice(g.KINDS[:6]))
    if road in g.KINDS[:6]:
        y=lengthen(g.small_motor(rng,road,key!='train')[0],n) if road in ('scooter','auto_rickshaw') else g.vehicle(n,rng,road,g.speed(temp),key!='train')[0]
        mix(y,rng.uniform(-2,16))
    if kind in ('phone','mixed') or rng.random()<.2:mix(lengthen(g.phone(rng,key!='train')[0],n),rng.uniform(-3,15))
    if kind=='construction':mix(g.machine(n,rng,str(rng.choice(g.MACHINES)),novel=key!='train'),rng.uniform(-2,15))
    if rng.random()<.22:mix(lengthen(g.stationary_motor(rng,key!='train'),n),rng.uniform(-2,13))
    count=int(rng.choice([1,2,3],p=[.7,.23,.07]))
    rotor=[np.zeros_like(a[-m:]) for a in bed]
    for j in range(count):
        if test:
            x=pub[(i//20+13*j)%24]
            pos=int(rng.uniform(.12,.88)*(len(x)-m))
            y=render3(x[pos:pos+m])
        elif rng.random()<.38 and j==0:
            good=[sid for sid in ids if min(map(len,g.bank.clips[sid]))>=m]
            raw=crop(g.bank.clips[str(rng.choice(good))],m)
            y=raw if rng.random()<.5 else render3(raw[0][:,1])
        else:
            y=render3(g.tuned(m,rng,key!='train')[0])
        dist=int(rng.choice([20,60,150,250,350,500]))
        y=[travel(a,dist,temp,rh) for a in y]
        scale=rng.uniform(.35,1)/rms(y)
        for a,b in zip(rotor,y):a+=b*scale
    levels=[-10.,0.] if test or key=='val' else [float(rng.uniform(-18,-6)),float(rng.uniform(-5,6))]
    fade=np.clip(np.arange(m)/(FS*rng.uniform(.05,.8)),0,1)[:,None].astype('f')
    groups=[bed]
    for db in levels:
        arr=[a.copy() for a in bed]
        for a,b in zip(arr,rotor):a[-m:]+=fade*b*(rms(bed)/rms(rotor)*10**(db/20))
        groups.append(arr)
    gain=min(1.,29000/max(float(abs(a).max()) for arr in groups for a in arr))
    samples=[[np.round(a*gain).astype('f') for a in group] for group in groups]
    if keep:return samples
    z=np.stack([seq(group) for group in samples])
    return z,dict(kind=kind,start=start,seed=seed,temperature=temp,count=count,levels=levels)
def job(key,idx):
    f=D/f'{key}_{idx:04}.npz'
    if f.exists():return
    z,meta=make(key,idx)
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as w:np.savez(w,z=z,meta=json.dumps(meta))
    tmp.replace(f)
if __name__=='__main__':
    prepare()
    if 'sample' in sys.argv:
        init()
        for key in counts:
            t=time.time();job(key,5);job(key,14);print(key,time.time()-t)
    else:
        tasks=[(k,i) for i in range(max(counts.values())) for k in counts if i<counts[k]]
        start=time.time()
        with ProcessPoolExecutor(32,mp_context=mp.get_context('fork'),initializer=init) as pool:
            for i,fut in enumerate(as_completed([pool.submit(job,*t) for t in tasks]),1):
                fut.result()
                if i%50==0 or i==len(tasks):print(i,len(tasks),round(time.time()-start,1))
        (D/'complete.json').write_text(json.dumps(counts))
