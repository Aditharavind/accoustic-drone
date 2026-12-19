"""Determinism, reference air-loss table, paired levels, climate and data integrity."""
from pathlib import Path
import json
import numpy as np
from climate_mix import air_db_m,speed,travel,machine,MACHINES,WIN,D
from collections import Counter
def check():
    freq=np.array([63,125,250,500,1000,2000,4000,8000])
    expected=np.array([.1,.3,1.1,2.8,5.,9.,22.9,76.6])
    assert np.allclose(air_db_m(freq,20,70)*1000,expected,atol=.1,rtol=.02)
    assert speed(-10)<speed(25)<speed(45)
    assert not np.allclose(air_db_m(freq,-10,60),air_db_m(freq,45,60))
    assert not np.allclose(air_db_m(freq,25,15),air_db_m(freq,25,95))
    x=np.random.default_rng(123).standard_normal((WIN,9),dtype='f')
    for c in (-10,10,25,45):
        for h in (15,60,95):
            assert np.all(np.diff(air_db_m(freq,c,h))>0)
            y=[travel(x,d,c,h) for d in [10,50,200,500]]
            assert np.allclose(y[0],x,atol=3e-6)
            assert np.all(np.diff([a.std() for a in y])<0)
    for k in MACHINES:
        for seed in range(5):
            v=machine(WIN,np.random.default_rng(seed),k)
            assert np.isfinite(v).all() and v.std()>.001
            assert np.array_equal(v,machine(WIN,np.random.default_rng(seed),k))
    print('Atmosphere and six machine generators passed',flush=True)
def dataset():
    from any_mix import BANK
    with np.load(BANK) as f:cats,folds=f['cats'],f['folds']
    rows=[];validation=[]
    for j in range(132):
        with np.load(D/'blocks'/f'{j:03d}.npz') as f:
            meta=json.loads(str(f['meta']))
            assert len(meta)==100 and f['x'].shape==(100,3,126) and np.isfinite(f['x']).all()
            for r in meta:
                idx=r['noise']
                assert idx is None or (folds[idx]==4 if j<12 else folds[idx]<=3)
                assert -10<=r['temperature_c']<=45 and 15<=r['rh_pct']<=95
                assert np.isfinite(r['snr']).all() and r['snr'][0]<r['snr'][1]
            (validation if j<12 else rows).extend(meta)
    assert len({r['seed'] for r in rows+validation})==13200
    print('Verified all blocks')
    info=dict(groups=len(rows),validation=len(validation),machines=dict(Counter(r['machine'] for r in rows)),
              real_noise=dict(Counter(str(cats[r['noise']]) for r in rows if r['noise'] is not None)),
              temperatures=np.histogram([r['temperature_c'] for r in rows],[-10,0,10,20,30,40,45])[0].tolist(),
              snr_percentiles=np.percentile([r['snr'] for r in rows],[5,50,95],axis=0).tolist())
    (D/'audit.json').write_text(json.dumps(info,indent=2))
    print(info['temperatures'],info['machines'])
if __name__=='__main__':
    check()
    if len(list((D/'blocks').glob('*.npz')))==132:dataset()
