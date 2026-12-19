"""Older and current two-second windows, taken three seconds apart in continuous scenes."""
from propagation import *
from fine import frame
from pathlib import Path
ROOT=Path('runs/change_1218')
def make_change(i,split):
    seed=91200000+i
    rng=np.random.default_rng(seed)
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    n=5*FS
    kind=KINDS[i%6]
    sid='check_2' if rng.random()<.27 else str(rng.choice(base.bg_ids))
    arr=[a[:15*FS] for a in road.site] if sid=='check_2' else mix.clips[sid]
    start=rng.integers(0,min(map(len,arr))-n+1)
    bg=[a[start:start+n].astype('f') for a in arr]
    ref=level(bg)
    # Both the control and positives can contain a new engine or other foreground event.
    def environmental():
        cats=['engine','car_horn','siren','chainsaw','hand_saw','train','airplane','wind','insects','helicopter','vacuum_cleaner','rain']
        sel=base.esc
        if rng.random()<.8:sel=sel[mix.cats[sel]==str(rng.choice(cats))]
        return mix.crop(mix.bank[int(rng.choice(sel))],n,rng)
    if kind=='equipment':env=machine(n,rng,str(rng.choice(MACHINES)),False)
    elif kind=='recorded':env=environmental()
    else:env=vehicle(n,rng,kind,speed(c),False)[0]
    wind=rng.uniform(-20,3) if rng.random()<.55 else None
    for a in bg:
        if wind is not None:
            w=mix.wind(n,rng)
            a+=w*(ref/mix.rms(w)*10**(wind/20))
    def add(x,strength):
        for a in bg:
            e=render(x,rng,c)
            a+=e*(ref/mix.rms(e)*10**((strength+rng.uniform(-2,2))/20))
    arrival=rng.random()<.43
    if rng.random()<.48:add(environmental(),rng.uniform(-10,7))
    if arrival:
        delay=rng.uniform(2,3.8)
        env*=np.clip((np.arange(n)/FS-delay)/rng.uniform(.15,1.2),0,1)
    if rng.random()<.92:add(env,rng.uniform(-6,13))
    older=[a[:WIN] for a in bg]
    now=[a[-WIN:] for a in bg]
    count=int(rng.choice([1,2,3],p=[.76,.18,.06]))
    sources=[np.zeros_like(a) for a in now]
    real=rng.random()<.34
    for j in range(count):
        if real and j==0:
            sid2=str(rng.choice(base.real_ids))
            tracks=mix.clips[sid2]
            left=rng.integers(0,min(map(len,tracks))-WIN+1)
            parts=[a[left:left+WIN].astype('f') for a in tracks]
        else:
            mono=tuned(WIN,rng,False)[0]
            parts=[render(mono,rng,c) for _ in bg]
        dist=int(rng.choice([50,100,200,350,500]))
        parts=[travel(a,dist,c,rh) for a in parts]
        fade=np.clip((np.arange(WIN)/FS-rng.uniform(-1.5,.8))/rng.uniform(.15,1.),0,1)
        for a,b in zip(sources,parts):a+=b*(fade[:,None]/level(parts))
    levels=[float(rng.uniform(-17,-6)),float(rng.uniform(-6,5))]
    norm=level(now)/level(sources)
    variants=[older,now]+[[a+b*norm*10**(val/20) for a,b in zip(now,sources)] for val in levels]
    gain=min(1.,30000/max(float(abs(a).max()) for row in variants for a in row))
    y=np.stack([frame(np.stack(row)*np.float32(gain)) for row in variants]).astype('e')
    assert np.isfinite(y).all()
    return dict(seed=seed,levels=levels,kind=kind,sid=sid,count=count,real=real,arrival=arrival),dict(fine=y)
if __name__=='__main__':
    ex.prepare()
    lib.make=make_change
    lib.D=ROOT
    jobs=[('train',i,6) for i in range(400)]
    t=time.monotonic()
    with ProcessPoolExecutor(32) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,f.result(),round(time.monotonic()-t,2))
