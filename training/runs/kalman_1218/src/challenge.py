"""New seeds for calibration and a harder challenge with simultaneous engine recordings."""
from render import *
def make_extra(i,split):
    final=split=='challenge'
    seed=(71370000 if final else 70370000)+i
    rng=np.random.default_rng(seed)
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    n=5*FS
    kind=KINDS[i%6]
    event=(i//6)%24
    site=(i//6)%2==0
    if site:
        sid='check_2'
        lo,hi=(22,30) if final else (16,21)
        arr=[a[lo*FS:hi*FS] for a in road.site]
    else:
        sid=str(rng.choice(ex.holdout if final else mix.SPLIT['calibration']))
        arr=mix.clips[sid]
    start=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[start:start+n].astype('f') for a in arr]
    cats=['engine','car_horn','chainsaw','train','hand_saw','siren','vacuum_cleaner','washing_machine']
    cat=str(rng.choice(cats)); ids=np.flatnonzero((mix.folds==(5 if final else 4))&(mix.cats==cat))
    index=int(rng.choice(ids))
    extra=mix.crop(mix.bank[index],n,rng)
    if kind=='equipment':
        engine=machine(n,rng,str(rng.choice(MACHINES)),True)
    elif kind=='recorded':engine=None
    else:engine,_=vehicle(n,rng,kind,speed(c),True)
    beds=[]
    db=float(rng.uniform(-4,15))
    noise_db=float(rng.uniform(-10,6)) if engine is not None else db
    wind=rng.uniform(-16,2) if rng.random()<.5 else None
    for a in bg:
        y=a.copy()
        if wind is not None:
            v=mix.wind(n,rng)
            y+=v*(mix.rms(a)/mix.rms(v)*10**(wind/20))
        for source,level in [(engine,db),(extra,noise_db)]:
            if source is None:continue
            e=render(source,rng,c)
            y+=e*(mix.rms(a)/mix.rms(e)*10**((level+rng.uniform(-3,3))/20))
        beds.append(y)
    count=1 if not final or i<144 else 2
    distance=int(rng.choice([50,100,200,350,500]))
    src=[np.zeros_like(a) for a in bg]
    for j in range(count):
        mono=scenes.public[(event+7*j)%24][1] if final else tuned(n,rng,True)[0]
        for a in src:
            z=travel(render(mono,rng,c),distance,c,rh)
            a+=z/mix.rms(z)
    norm=np.sqrt(np.mean([mix.rms(b)**2 for b in beds])/np.mean([mix.rms(a)**2 for a in src]))
    levels=[-10.,0.,10.] if final else [0.]
    variants=[beds]+[[b+z*(norm*10**(level/20)) for b,z in zip(beds,src)] for level in levels]
    gain=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    rows=[compute([a*gain for a in row]) for row in variants]
    assert all(v['valid'].all() for v in rows)
    params=dict(seed=seed,kind=kind,detail=cat,index=index,event=event,site=site,sid=sid,levels=levels,count=count,temp=c,rh=rh)
    return params,{k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':
    import render as lib
    lib.make=make_extra
    scenes.prepare()
    ex.prepare()
    jobs=[('tune',j,4) for j in range(96)]+[('challenge',j,2) for j in range(144)]
    t=time.monotonic()
    with ProcessPoolExecutor(40) as pool:
        for i,job in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,job.result(),round(time.monotonic()-t,2))
