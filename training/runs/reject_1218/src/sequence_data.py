"""Three successive acoustic observations under a matched interferer."""
from propagation import *
from traffic_data import DEST
def seq(i,split):
    seed=105400000+i
    rng=np.random.default_rng(seed)
    n=3*FS
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    site=rng.random()<.19
    sid='check_2' if site else str(rng.choice(base.bg_ids))
    arr=[a[:15*FS] for a in road.site] if site else mix.clips[sid]
    def sample(arr):
        start=rng.integers(0,min(map(len,arr))-n+1)
        return [a[start:start+n].astype('f') for a in arr]
    bg=sample(arr)
    ref=level(bg)
    kind=KINDS[i%6]
    plate=rng.random()<.5
    def transfer(x):
        return [render(x,rng,c) if plate else paths(x,rng,speed(c)) for _ in bg]
    def event():
        cat=str(rng.choice(['wind','rain','insects','engine','train','siren','chainsaw','airplane','car_horn','hand_saw','vacuum_cleaner','washing_machine','helicopter','chirping_birds','snoring']))
        idx=int(rng.choice(base.esc[mix.cats[base.esc]==cat]))
        return mix.crop(mix.bank[idx],n,rng)
    def add(x,db):
        if rng.random()<.31:
            rise=np.clip((np.arange(n)/FS-rng.uniform(-.1,2.25))/rng.uniform(.1,1.),0,1)
            x=x*(rise if rng.random()<.65 else rise[::-1])
        for a,b in zip(bg,transfer(x)):
            a+=b*(ref/mix.rms(b)*10**((db+rng.uniform(-2,2))/20))
    if rng.random()<.63:
        db=float(rng.uniform(-17,2))
        for a in bg:
            w=mix.wind(n,rng)
            a+=w*(ref/mix.rms(w)*10**(db/20))
    if rng.random()<.56:add(event(),rng.uniform(-10,7))
    if rng.random()<.9:
        if kind=='equipment':y=machine(n,rng,str(rng.choice(MACHINES)),rng.random()<.5)
        elif kind=='recorded':y=event()
        else:y=vehicle(n,rng,kind,speed(c),rng.random()<.5)[0]
        add(y,rng.uniform(-5,16))
    count=int(rng.choice([1,2,3],p=[.73,.22,.05]))
    real=rng.random()<.50
    drone=[np.zeros_like(a) for a in bg]
    sid2=None
    for j in range(count):
        if real and j==0:
            sid2=str(rng.choice(base.real_ids))
            sig=sample(mix.clips[sid2])
            if rng.random()<.55:sig=transfer(sig[int(rng.integers(3))][:,1])
        else:sig=transfer(tuned(n,rng,rng.random()<.38)[0])
        m=int(rng.choice([30,60,120,250,500]))
        sig=[travel(a,m,c,rh) for a in sig]
        norm=level(sig)
        for a,b in zip(drone,sig):a+=b/norm
    db=float(rng.uniform(-12,7))
    envelope=np.clip((np.arange(n)/FS-rng.uniform(-.5,1.8))/rng.uniform(.1,.8),0,1) if rng.random()<.38 else np.ones(n)
    g=(level(bg)/level(drone)*10**(db/20)*envelope[:,None]).astype('f')
    variants=[bg,[a+b*g for a,b in zip(bg,drone)]]
    gain=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    y=np.stack([compute([a*gain for a in row])['fine'] for row in variants])
    assert np.isfinite(y).all()
    return dict(seed=seed,kind=kind,sid=sid,sid2=sid2,real=real,count=count,plate=plate,snr=db),dict(fine=y)
if __name__=='__main__':
    ex.prepare();lib.make=seq;lib.D=DEST
    jobs=[('sequence',i,6) for i in range(600)]
    t=time.monotonic()
    with ProcessPoolExecutor(32) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
