"""Fixed source strength, then geometric spreading and frequency-dependent air absorption."""
from render import *
from spatial import compute as original
from climate_paths import paths
from concurrent.futures import ProcessPoolExecutor,as_completed
from skyear.noise import DIFFUSE
import render as lib
from eval_public import collect
def both(arr):
    old=original(arr)
    assert old['valid'].all()
    return dict(old,fine=compute(arr)['fine'])
def level(aa):return float(np.sqrt(np.mean([mix.rms(a)**2 for a in aa])))
def scene(i,split):
    is_esc=split=='esc'
    rng=np.random.default_rng((85200000 if is_esc else 84200000)+i)
    c=float(rng.uniform(-10,45));rh=float(rng.uniform(15,95))
    n=5*FS
    # Keep all source identities represented at each of four sites, in quiet and traffic.
    event=i%24; case=i//24
    sid=ex.holdout[case%4] if not is_esc else str(rng.choice(ex.holdout))
    arr=mix.clips[sid]
    start=int(rng.integers(0,min(map(len,arr))-n+1))
    bg=[a[start:start+n].astype('f') for a in arr]
    reference=level(bg)
    kind='ambient'
    if is_esc:
        idx=int(np.flatnonzero(mix.folds==5)[i])
        kind=str(mix.cats[idx])
        extra=mix.crop(mix.bank[idx],n,rng)
        strength=float(rng.uniform(-3,12))
    elif case>=4:
        kind=['car','truck','motorcycle','bus'][(case+event)%4]
        extra=vehicle(n,rng,kind,speed(c),True)[0]
        strength=float(rng.uniform(0,10))
    if kind!='ambient':
        add=[paths(extra,rng,speed(c),diffuse=kind in DIFFUSE) for _ in arr]
        gain=reference/level(add)*10**(strength/20)
        for b,z in zip(bg,add):
            b+=gain*z
            if not is_esc:
                w=mix.wind(n,rng)
                b+=w*reference/mix.rms(w)*.6
    variants=[bg]
    snr=[]
    meta=dict(seed=(85200000 if is_esc else 84200000)+i,kind=kind,sid=sid,event=event,temp=c,rh=rh,start=start)
    if not is_esc:
        name,wave=public[event]
        # Random crop near the event middle. No loudest-window selection here.
        center=int(rng.uniform(.28,.72)*max(0,len(wave)-n))
        src=[paths(wave[center:center+n],rng,speed(c)) for _ in bg]
        ref=level(src)
        for m,db in [(200,20),(500,20),(500,30)]:
            added=[travel(s*(reference/ref*10**(db/20)),m,c,rh) for s in src]
            snr.append(float(20*np.log10(level(added)/level(bg))))
            variants.append([a+b for a,b in zip(bg,added)])
        meta.update(snr=snr,source=name,offset=center)
    gain=min(1.,29800/max(float(abs(a).max()) for row in variants for a in row))
    rows=[both([a*gain for a in row]) for row in variants]
    return meta,{k:np.stack([r[k] for r in rows]) for k in rows[0]}
if __name__=='__main__':
    ex.prepare()
    public=[(label,x) for label,clips in collect('data_public').items() for x in clips]
    assert len(public)==24 and min(len(x) for _,x in public)>=80000
    lib.make=scene
    jobs=[('range',j,2) for j in range(96)]+[('esc',j,4) for j in range(100)]
    t=time.monotonic()
    with ProcessPoolExecutor(20) as pool:
        for i,job in enumerate(as_completed([pool.submit(block,j) for j in jobs])):print(i+1,job.result(),round(time.monotonic()-t,2))
