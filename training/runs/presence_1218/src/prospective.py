"""Fresh simulated challenge. Freeze the detector before scoring. Reused recordings are not new flights."""
from propagation import *
from pairs import DEST
def case(i,split):
    seed=121100000+i
    rng=np.random.default_rng(seed)
    n=10*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    event=i//6%24
    sid=ex.holdout[(event+i%6+i//144)%4]
    orig=mix.clips[sid]
    left=int(rng.integers(0,min(map(len,orig))-n+1))
    bg=[x[left:left+n].astype('f') for x in orig]
    ref=level(bg)
    kind=KINDS[i%6];plate=(event+i//144)%2==0
    def transfer(z):
        return [render(z,rng,c) if plate else paths(z,rng,speed(c)) for _ in bg]
    pool=np.flatnonzero((mix.folds==5)&np.isin(mix.cats,['engine','train','chainsaw','siren','hand_saw','vacuum_cleaner','car_horn','insects','wind','helicopter','rain','airplane','chirping_birds']))
    extra=np.concatenate([mix.bank[j] for j in rng.choice(pool,2,replace=False)]).astype('f')
    if kind=='equipment':motor=machine(n,rng,MACHINES[(i//6)%6],True)
    elif kind=='recorded':motor=None
    else:motor=vehicle(n,rng,kind,speed(c),True)[0]
    for mono,db in [(extra,rng.uniform(-9,6)),(motor,rng.uniform(-3,14))]:
        if mono is None:continue
        if rng.random()<.6:
            rise=np.clip((np.arange(n)/FS-rng.uniform(.4,5))/rng.uniform(.1,1.2),0.,1.)
            mono=mono*(rise if rng.random()<.7 else rise[::-1])
        z=transfer(mono)
        for a,b in zip(bg,z):a+=b*(ref/level(z)*10**(db/20))
    wind=float(rng.uniform(-18,1))
    for a in bg:
        w=mix.wind(n,rng)
        a+=w*(ref/mix.rms(w)*10**(wind/20))
    start=float(rng.choice([3.,3.5,4.,4.5,5.]))
    block=slice(int(start*FS),int((start+5)*FS))
    count=1+i//144
    source=[np.zeros_like(a[block]) for a in bg]
    for k in range(count):
        wave=public[(event+13*k)%24][1]
        offset=int(rng.uniform(.12,.88)*max(0,len(wave)-5*FS))
        mono=wave[offset:offset+5*FS]
        t=np.arange(5*FS)/FS
        envelope=np.clip(np.minimum(t,5-t)/rng.uniform(.18,.73),0.,1.)
        az=transfer((mono*envelope).astype('f'))
        norm=level(az)
        for a,b in zip(source,az):a+=b/norm
    ref_source=level(source)
    attenuated=[travel(a*(ref/ref_source),500,c,rh) for a in source]
    variants=[bg]
    current=level([a[block] for a in bg])
    db0=20*np.log10(level(attenuated)/current)
    levels=[-10.,0.,float(20.+db0),float(30.+db0)]
    for db in [-10.-db0,-db0,20.,30.]:
        copies=[x.copy() for x in bg]
        for a,b in zip(copies,attenuated):a[block]+=b*10**(db/20)
        variants.append(copies)
    gain=min(1.,29500/max(float(abs(x).max()) for row in variants for x in row))
    rows=[both([x*gain for x in row]) for row in variants]
    return dict(seed=seed,kind=kind,event=event,sid=sid,count=count,start=start,levels=levels,c=c,rh=rh,plate=plate),{k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':
    ex.prepare()
    public=[(label,x) for label,clips in collect('data_public').items() for x in clips]
    assert len(public)==24 and min(len(x) for _,x in public)>=80000
    lib.make=case;lib.D=DEST
    jobs=[('fresh',i,1) for i in range(288)]
    t=time.monotonic()
    with ProcessPoolExecutor(22) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
