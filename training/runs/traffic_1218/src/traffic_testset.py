"""Test only. Public sources and different cylinder configurations. Same noise for all SNRs."""
import numpy as np
import json,torch
from concurrent.futures import ProcessPoolExecutor
import any_scenarios as scenes
import any_cache
from skyear.physics_ensemble import PhysicsEnsemble,ensemble_score
from skyear.hybrid import Hybrid
from skyear.presence import array_scores
from scipy.special import logit
import traffic_mix as tm
from traffic_mix import FS,D,mix,vehicle,VEHICLES
from pathlib import Path
def init():
    global det
    torch.set_num_threads(1)
    det=PhysicsEnsemble(json.loads(Path('runs/physics/config.json').read_text()))
def extract(arrays):
    info=any_cache.compute(arrays)
    v=info['valid']
    raw,mask,_=Hybrid.score(det,arrays)
    assert np.array_equal(v,mask)
    aux=logit(np.clip(array_scores(det.aux,info['x'],v),.005,.995))
    h=det.committee.evidence(info['x'],v)
    return dict(info,base=ensemble_score(raw,aux,h,info['penalty'],det.config))
def case(i):
    dest=D/'heldout'/f'{i:03d}.npz'
    if dest.exists():return i
    rng=np.random.default_rng(908300+i)
    kind=list(VEHICLES)[(i%24)%4]
    use_site=i>=24
    if use_site:
        start=rng.integers(22*FS,25*FS)
        bg=[a[start:start+5*FS].astype('f') for a in tm.site]
    else:
        _,start,bg=scenes.background(rng)
    engine,params=vehicle(5*FS,rng,kind,True)
    sound=scenes.public[i%24][1]
    beds=[];drones=[]
    level=rng.uniform(-6,9)
    for src in bg:
        car=mix.paths(engine,rng)
        bed=src+car*mix.rms(src)/mix.rms(car)*10**(level/20)
        dr=mix.paths(sound,rng)
        beds.append(bed)
        drones.append(dr*mix.rms(bed)/mix.rms(dr))
    variants=[beds]+[[a+v*10**(db/20) for a,v in zip(beds,drones)] for db in (-10,0,10)]
    gain=min(1.,30000/max(np.abs(a).max() for v in variants for a in v))
    rows=[extract([a*gain for a in v]) for v in variants]
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez(f,meta=json.dumps(dict(params,source=i%24,site=use_site)),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    dest.with_suffix('.tmp').replace(dest)
    return i
if __name__=='__main__':
    (D/'heldout').mkdir(exist_ok=True)
    tm.prepare()
    scenes.prepare()
    with ProcessPoolExecutor(10,initializer=init) as pool:
        for i in pool.map(case,range(48)):print(i,flush=True)
