"""Test a fixed source at 500 m on fresh controlled scenes. No range calibration."""
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import generate_hybrid as g
from refine import summarize,run,D
def scene(i):
    # Use newly generated backgrounds, all ten kinds, no signal in controls.
    clips=g.make('test',480+i,keep=True)
    bed=clips[0]
    rng=np.random.default_rng(7121230+i)
    n=len(bed[0])
    temp=float(rng.choice([10,20,30,40,45,50]))
    humidity=float(rng.uniform(15,95))
    wave=g.pub[(i//10)%24]
    start=3 if n==7*g.FS else 0
    length=n-g.FS*start
    pos=int((len(wave)-length)*rng.uniform(.08,.92))
    source=[g.render(wave[pos:pos+length],rng,temp) for a in bed]
    def rms(arr):return max(1e-6,np.mean([g.g.bank.rms(a)**2 for a in arr])**.5)
    level=rms(bed)/rms(source)
    variants=[bed]
    for snr10 in (20,30):
        audio=[a.copy() for a in bed]
        for a,b in zip(audio,source):
            a[-length:]+=g.travel(b,500,temp,humidity)*(level*10**(snr10/20))
        variants.append(audio)
    gain=min(1.,29500/max(float(abs(a).max()) for row in variants for a in row))
    z=np.stack([g.seq([np.rint(a*gain).astype('f') for a in row]) for row in variants])
    return z,dict(start=start,kind=g.g.KINDS[i%10],temperature=temp)
if __name__=='__main__':
    cfg=json.loads((D/'final.json').read_text())
    g.prepare()
    with ProcessPoolExecutor(24,mp_context=mp.get_context('fork'),initializer=g.init) as pool:
        dataset=list(pool.map(scene,range(240)))
    tables=summarize(dataset,cfg)
    result=dict(traffic=run(tables,cfg,cfg['support_floor']),default=run(tables,cfg,-np.inf))
    (D/'range.json').write_text(json.dumps(dict(source_snr_db_at_10m=[20,30],path_m=500,results=result),indent=2))
    print(result)
