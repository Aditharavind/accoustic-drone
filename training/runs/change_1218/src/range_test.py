"""Five seconds of ambient history, then a five-second event at fixed modeled range."""
from make_changes import *
def trial(i,split):
    event=i%24
    rng=np.random.default_rng(95300000+i)
    n=10*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    sid=ex.holdout[(event+i//24)%4]
    arr=mix.clips[sid]
    offset=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[offset:offset+n].astype('f') for a in arr]
    amb=level(bg)
    kind='ambient'
    if i>=48:
        kind=['car','bus','truck','motorcycle'][(i//24+event)%4]
        engine=vehicle(n,rng,kind,speed(c),True)[0]
        db=float(rng.uniform(0,10))
        for a in bg:
            noise=paths(engine,rng,speed(c))
            wind=mix.wind(n,rng)
            a+=noise*(amb/mix.rms(noise)*10**(db/20))+wind*(amb/mix.rms(wind)*.6)
    name,mono=scenes.public[event]
    # Apply a short acoustic fade at the edges. Calibrate before propagation.
    t=np.arange(5*FS)/FS
    sound=(mono*np.clip(np.minimum(t,5-t)/.4,0.,1.)).astype('f')
    sound3=[paths(sound,rng,speed(c)) for _ in bg]
    ref=level(sound3)
    source=[travel(a*(amb/ref),500,c,rh) for a in sound3]
    variants=[bg]
    received=[]
    for db in [20,30]:
        row=[a.copy() for a in bg]
        for a,y in zip(row,source):a[-len(y):]+=y*10**(db/20)
        received.append(float(db+20*np.log10(level(source)/level([x[5*FS:] for x in bg]))))
        variants.append(row)
    gain=min(1.,29500/max(float(abs(a).max()) for row in variants for a in row))
    rr=[both([a*gain for a in row]) for row in variants]
    return dict(seed=95300000+i,kind=kind,sid=sid,event=event,source=name,start=5.,received=received),{k:np.stack([r[k] for r in rr]) for k in rr[0]}
if __name__=='__main__':
    ex.prepare()
    scenes.prepare()
    lib.make=trial
    lib.D=ROOT
    jobs=[('far',i,1) for i in range(96)]
    t=time.monotonic()
    with ProcessPoolExecutor(28) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
