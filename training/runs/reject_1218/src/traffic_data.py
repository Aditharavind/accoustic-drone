"""Matched traffic-only, drone-only and simultaneous mixtures. No identity supervision."""
from propagation import *
from fine import frame
from pathlib import Path
DEST=Path('runs/reject_1218')
KINDS=['car','bus','truck','motorcycle','machinery','recorded']
def make_group(i,split):
    train=split=='train'
    seed=(101400000 if train else 102400000)+i
    rng=np.random.default_rng(seed)
    n=WIN
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    site=rng.random()<.25
    sid='check_2' if site else str(rng.choice(base.bg_ids if train else mix.SPLIT['calibration']))
    arr=[a[:15*FS] if train else a[16*FS:21*FS] for a in road.site] if site else mix.clips[sid]
    start=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[start:start+n].astype('f') for a in arr]
    kind=KINDS[i%6]
    use_plate=rng.random()<.5
    def transfer(audio):
        return render(audio,rng,c) if use_plate else paths(audio,rng,speed(c))
    def clip(cats):
        pool=base.esc if train else base.validation
        k=str(rng.choice(cats))
        idx=int(rng.choice(pool[mix.cats[pool]==k]))
        return mix.crop(mix.bank[idx],n,rng),k
    def add(row,src,db):
        ref=level(row)
        for a in row:
            y=transfer(src)
            a+=y*(ref/mix.rms(y)*10**((db+rng.uniform(-3,3))/20))
    if rng.random()<.52:
        db=float(rng.uniform(-18,3))
        for a in bg:
            w=mix.wind(n,rng)
            a+=w*(mix.rms(a)/mix.rms(w)*10**(db/20))
    if rng.random()<.42:
        y,_=clip(['wind','rain','insects','chirping_birds','footsteps','crow','breathing'])
        add(bg,y,rng.uniform(-12,4))
    noise=[a.copy() for a in bg]
    detail=kind
    if kind=='machinery':
        detail=str(rng.choice(MACHINES))
        sound=machine(n,rng,detail,not train)
    elif kind=='recorded':
        sound,detail=clip(['engine','train','chainsaw','siren','hand_saw','vacuum_cleaner','car_horn','washing_machine'])
    else:sound=vehicle(n,rng,kind,speed(c),not train or rng.random()<.28)[0]
    if rng.random()<.28:
        env=np.clip((np.arange(n)/FS-rng.uniform(-.1,1.2))/rng.uniform(.08,.8),0,1)
        sound=sound*(env if rng.random()<.5 else env[::-1])
    add(noise,sound,rng.uniform(-5,16))
    if rng.random()<.58:
        second,_=clip(['engine','train','chainsaw','siren','hand_saw','vacuum_cleaner','car_horn','helicopter','airplane'])
        add(noise,second,rng.uniform(-11,5))
    count=int(rng.choice([1,2,3],p=[.77,.18,.05]))
    real=train and rng.random()<.24
    drone=[np.zeros_like(a) for a in bg]
    for j in range(count):
        if real and j==0:
            clips=mix.clips[str(rng.choice(base.real_ids))]
            t=rng.integers(0,min(map(len,clips))-n+1)
            sig=[a[t:t+n].astype('f') for a in clips]
        else:
            mono=tuned(n,rng,not train)[0]
            sig=[transfer(mono) for _ in bg]
        m=int(rng.choice([30,60,120,250,500]))
        sig=[travel(a,m,c,rh) for a in sig]
        norm=level(sig)
        for a,b in zip(drone,sig):a+=b/norm
    def plus(row,db):
        g=level(row)/level(drone)*10**(db/20)
        return [a+b*g for a,b in zip(row,drone)]
    weak=float(rng.uniform(-16,-6)) if train else -10.
    strong=float(rng.uniform(-5,9)) if train else 0.
    variants=[bg,noise,plus(bg,rng.uniform(-10,8)),plus(noise,weak),plus(noise,strong)]
    common=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    f=np.stack([frame(np.stack(row)*np.float32(common)) for row in variants]).astype('e')
    assert np.isfinite(f).all()
    return dict(seed=seed,kind=kind,detail=detail,sid=sid,real=real,count=count,plate=use_plate,weak=weak,strong=strong),dict(fine=f)
if __name__=='__main__':
    ex.prepare()
    lib.make=make_group
    lib.D=DEST
    jobs=[('train',i,6) for i in range(440)]+[('val',i,6) for i in range(60)]
    t=time.monotonic()
    with ProcessPoolExecutor(36) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
