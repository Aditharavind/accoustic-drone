"""Same site with and without each source. Separate seeds and public recordings."""
from propagation import *
from traffic_data import DEST
def make_pure(i,split):
    event=i//6
    kind=KINDS[i%6]
    seed=103400000+i
    rng=np.random.default_rng(seed)
    n=FS*5
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    site=ex.holdout[(event+i%6)%len(ex.holdout)]
    arr=mix.clips[site]
    j=int(rng.integers(0,min(map(len,arr))-n+1))
    bg=[a[j:j+n].astype('f') for a in arr]
    detail=kind
    if kind=='equipment':
        detail=MACHINES[event%len(MACHINES)]
        sound=machine(n,rng,detail,True)
    elif kind=='recorded':
        detail=['engine','train','chainsaw','car_horn','hand_saw','vacuum_cleaner','siren','washing_machine'][event%8]
        ids=np.flatnonzero((mix.cats==detail)&(mix.folds==5))
        sound=mix.crop(mix.bank[ids[event//8]],n,rng)
    else:sound=vehicle(n,rng,kind,speed(c),True)[0]
    plate=(event//4+i%6)%2==0
    def transfer(z):
        return [render(z,rng,c) if plate else paths(z,rng,speed(c)) for _ in bg]
    def plus(a,b,db):
        g=level(a)/level(b)*10**(db/20)
        return [x+y*g for x,y in zip(a,b)]
    db=float(rng.uniform(0,15))
    traffic=plus(bg,transfer(sound),db)
    name,wave=public[event]
    off=int(rng.uniform(.28,.72)*max(0,len(wave)-n))
    drone=transfer(wave[off:off+n])
    variants=[bg,traffic,plus(bg,drone,0),plus(traffic,drone,-10),plus(traffic,drone,0)]
    gain=min(1.,29800/max(float(abs(a).max()) for row in variants for a in row))
    rows=[both([a*gain for a in row]) for row in variants]
    meta=dict(seed=seed,kind=kind,detail=detail,source=name,event=event,plate=plate,temp=c,site=site,traffic_db=db)
    return meta,{k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':
    ex.prepare()
    public=[(label,x) for label,clips in collect('data_public').items() for x in clips]
    assert len(public)==24 and min(len(x) for _,x in public)>=80000
    lib.make=make_pure;lib.D=DEST
    t=time.monotonic()
    with ProcessPoolExecutor(20) as pool:
        for i,f in enumerate(as_completed([pool.submit(block,('pure',j,1)) for j in range(144)])):print(i+1,f.result(),round(time.monotonic()-t,2))
