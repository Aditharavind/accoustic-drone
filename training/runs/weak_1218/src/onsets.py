"""New delayed-entry scenes for evaluation only. Listen before and after the event."""
from propagation import *
def onset(i,split):
    event=i//6
    kind=KINDS[i%6]
    seed=86200000+i
    rng=np.random.default_rng(seed)
    n=11*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    sid=str(rng.choice(ex.holdout))
    arr=mix.clips[sid]
    start=int(rng.integers(0,min(map(len,arr))-n+1))
    bg=[a[start:start+n].astype('f') for a in arr]
    if kind=='equipment':env=machine(n,rng,MACHINES[event%6],True)
    elif kind=='recorded':
        pool=np.flatnonzero((mix.folds==5)&np.isin(mix.cats,['engine','car_horn','train','siren','chainsaw','hand_saw']))
        clips=[mix.bank[j] for j in rng.choice(pool,3)]
        env=np.concatenate(clips)[:n].astype('f')
    else:env=vehicle(n,rng,kind,speed(c),True)[0]
    noise_db=rng.uniform(-3,10)
    wind_db=rng.uniform(-16,0)
    for a in bg:
        w=mix.wind(n,rng);e=render(env,rng,c)
        ref=mix.rms(a)
        a+=w*(ref/mix.rms(w)*10**(wind_db/20))
        a+=e*(ref/mix.rms(e)*10**(noise_db/20))
    name,mono=scenes.public[event]
    part=slice(3*FS,8*FS)
    ramp=np.minimum(1.,np.minimum(np.arange(5*FS),np.arange(5*FS)[::-1])/(FS*.5))
    m=int(rng.choice([50,150,250,500]))
    src=[travel(render(mono,rng,c),m,c,rh)*ramp[:,None] for _ in bg]
    gain=level([a[part] for a in bg])/level(src)
    variants=[bg]
    for db in [-10,0]:
        row=[a.copy() for a in bg]
        for a,s in zip(row,src):a[part]+=s*(gain*10**(db/20))
        variants.append(row)
    k=min(1.,29500/max(float(abs(a).max()) for row in variants for a in row))
    rows=[both([a*k for a in row]) for row in variants]
    return dict(seed=seed,kind=kind,event=event,sid=sid,noise_db=noise_db,source=name),{k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':
    scenes.prepare()
    ex.prepare()
    lib.make=onset
    jobs=[('entry',i,1) for i in range(144)]
    t=time.monotonic()
    with ProcessPoolExecutor(36) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
