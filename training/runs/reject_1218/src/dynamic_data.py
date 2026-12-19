"""Held-out noise arrivals followed by variable-time drone entries on continuous backgrounds."""
from propagation import *
from traffic_data import DEST
def scene2(i,split):
    cal=split=='dynamic'
    seed=(106400000 if cal else 107400000)+i
    rng=np.random.default_rng(seed)
    n=10*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    sid=str(rng.choice(mix.SPLIT['calibration'] if cal else ex.holdout))
    arr=mix.clips[sid]
    offset=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[offset:offset+n].astype('f') for a in arr]
    ref=level(bg)
    kind=KINDS[i%6]
    if kind=='equipment':e=machine(n,rng,MACHINES[(i//6)%6],True)
    elif kind=='recorded':e=None
    else:e=vehicle(n,rng,kind,speed(c),True)[0]
    pool=np.flatnonzero((mix.folds==(4 if cal else 5))&np.isin(mix.cats,['engine','train','chainsaw','siren','hand_saw','vacuum_cleaner','car_horn','insects','wind','helicopter','rain']))
    event=i//6%24
    start=float(rng.choice([3.,3.5,4.,4.5]))
    arrival=float(rng.uniform(1.25,5.))
    wind_db=float(rng.uniform(-20,1))
    clips=[mix.bank[int(x)] for x in rng.choice(pool,2,replace=False)]
    extra=np.concatenate(clips)[:n].astype('f')
    if rng.random()<.5 and e is not None:e*=np.clip((np.arange(n)/FS-arrival)/rng.uniform(.05,.9),0,1)
    else:extra*=np.clip((np.arange(n)/FS-arrival)/rng.uniform(.1,.8),0,1)
    for mono,db in [(e,rng.uniform(-4,11)),(extra,rng.uniform(-8,7))]:
        if mono is None:continue
        for a in bg:
            part=paths(mono,rng,speed(c))
            a+=part*(ref/mix.rms(part)*10**((db+rng.uniform(-2,2))/20))
    for a in bg:
        w=mix.wind(n,rng)
        a+=w*(ref/mix.rms(w)*10**(wind_db/20))
    rows=[bg]
    count=1
    region=slice(int(start*FS),int((start+5)*FS))
    count=1+((i//144)%2)
    source=[np.zeros_like(a[region]) for a in bg]
    for j in range(count):
        if cal:
            mono=tuned(5*FS,rng,True)[0]
        else:
            wave=public[(event+11*j)%24][1]
            left=int(rng.uniform(.25,.75)*max(0,len(wave)-5*FS))
            mono=wave[left:left+5*FS]
        # Use an alternative simulated plate response to stress renderer dependence.
        ramp=np.clip(np.minimum(np.arange(len(mono)),np.arange(len(mono))[::-1])/(rng.uniform(.2,1.)*FS),0,1)
        dist=int(rng.choice([50,150,300,500]))
        sig=[travel(paths((mono*ramp).astype('f'),rng,speed(c)),dist,c,rh) for _ in bg]
        norm=level(sig)
        for a,s in zip(source,sig):a+=s/norm
    gain=level([a[region] for a in bg])/level(source)
    for db in [-10.,0.]:
        row=[a.copy() for a in bg]
        for a,y in zip(row,source):a[region]+=y*(gain*10**(db/20))
        rows.append(row)
    common=min(1.,29500/max(float(abs(a).max()) for row in rows for a in row))
    calc=both
    rr=[calc([a*common for a in row]) for row in rows]
    return dict(seed=seed,kind=kind,sid=sid,event=event,count=count,start=start),{k:np.stack([r[k] for r in rr]) for k in rr[0]}
if __name__=='__main__':
    ex.prepare()
    public=[(label,x) for label,clips in collect('data_public').items() for x in clips]
    assert len(public)==24 and min(len(x) for _,x in public)>=80000
    lib.make=scene2;lib.D=DEST
    jobs=[(split,i,1) for split in ['dynamic','unseen'] for i in range(288)]
    t=time.monotonic()
    with ProcessPoolExecutor(23) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
