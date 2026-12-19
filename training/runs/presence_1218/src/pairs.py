"""Matched acoustic changes. Control and positive share all interference, boundary positions and gain."""
from propagation import *
from fine import frame
DEST=Path('runs/presence_1218')
def pair(i,split):
    seed=120500000+i
    rng=np.random.default_rng(seed)
    n=5*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    site=rng.random()<.2
    sid='check_2' if site else str(rng.choice(base.bg_ids))
    arr=[a[:15*FS] for a in road.site] if site else mix.clips[sid]
    def take(arr,size):
        offset=rng.integers(0,min(map(len,arr))-size+1)
        return [a[offset:offset+size].astype('f') for a in arr]
    bg=take(arr,n)
    ref=level(bg)
    kind=KINDS[i%6]
    plate=rng.random()<.48
    def transfer(x):
        return [render(x,rng,c) if plate else paths(x,rng,speed(c)) for _ in bg]
    def esc():
        cat=str(rng.choice(['wind','rain','insects','engine','train','siren','chainsaw','airplane','car_horn','hand_saw','vacuum_cleaner','washing_machine','helicopter','chirping_birds','snoring','breathing','footsteps']))
        pool=base.esc[mix.cats[base.esc]==cat] if rng.random()<.86 else base.esc
        idx=int(rng.choice(pool))
        return mix.crop(mix.bank[idx],n,rng)
    def add(x,db):
        if rng.random()<.62:
            gain=np.clip((np.arange(n)/FS-rng.uniform(.5,4.))/rng.uniform(.07,.98),0,1)
            x=x*(gain if rng.random()<.79 else gain[::-1])
        for a,b in zip(bg,transfer(x)):
            a+=b*(ref/mix.rms(b)*10**((db+rng.uniform(-2,2))/20))
    if rng.random()<.77:
        db=float(rng.uniform(-19,2))
        for a in bg:
            w=mix.wind(n,rng)
            a+=w*(ref/mix.rms(w)*10**(db/20))
    if rng.random()<.66:add(esc(),rng.uniform(-10,8))
    if rng.random()<.92:
        if kind=='equipment':y=machine(n,rng,str(rng.choice(MACHINES)),rng.random()<.53)
        elif kind=='recorded':y=esc()
        else:y=vehicle(n,rng,kind,speed(c),rng.random()<.5)[0]
        add(y,rng.uniform(-6,15))
    drone=[np.zeros_like(a[-WIN:]) for a in bg]
    count=int(rng.choice([1,2,3],p=[.69,.24,.07]))
    real=rng.random()<.43
    for j in range(count):
        if real and j==0:
            samples=take(mix.clips[str(rng.choice(base.real_ids))],WIN)
            sig=transfer(samples[int(rng.integers(3))][:,1]) if rng.random()<.67 else samples
        else:sig=transfer(tuned(WIN,rng,rng.random()<.34)[0])
        m=int(rng.choice([25,60,120,250,500]))
        sig=[travel(a,m,c,rh) for a in sig]
        norm=level(sig)
        for a,b in zip(drone,sig):a+=b/norm
    gain=np.clip((np.arange(WIN)/FS-rng.uniform(-1.6,.85))/rng.uniform(.1,.85),0,1)
    curr=[a[-WIN:] for a in bg]
    levels=[float(rng.uniform(-17,-7)),float(rng.uniform(-6,5))]
    scale=level(curr)/level(drone)
    variants=[[a[:WIN] for a in bg],curr]+[[a+b*(scale*10**(db/20)*gain[:,None]).astype('f') for a,b in zip(curr,drone)] for db in levels]
    common=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    y=np.stack([frame(np.stack(row)*np.float32(common)) for row in variants]).astype('e')
    assert np.isfinite(y).all()
    return dict(seed=seed,kind=kind,sid=sid,real=real,count=count,plate=plate,levels=levels),dict(fine=y)
if __name__=='__main__':
    ex.prepare();lib.make=pair;lib.D=DEST
    jobs=[('pairs',i,6) for i in range(720)]
    t=time.monotonic()
    with ProcessPoolExecutor(30) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
