import time,json
import numpy as np,torch
from stream import Detector
from temporal import D
from skyear.clean_presence import DecisionState
from skyear.presence import WIN,HOP
from compact import Compact
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
with np.load('runs/climate_1218/demo/construction.npz') as f:data=f['audio'].astype('f')
results={}
for name in ['temporal','pair','filtered']:
    detector=Detector(filtered=name=='filtered') if name!='pair' else Compact(['mlp','transformer'],json.loads(open('runs/physics/config.json').read()))
    rows=list(detector.replay(data))
    assert len(rows)==45
    changes=[(r['t_s'],r['alarm']) for i,r in enumerate(rows) if i==0 or rows[i-1]['alarm']!=r['alarm']]
    state=DecisionState(detector.config)
    times=[]
    for i,row in enumerate(rows):
        chunks=[a[i*HOP:i*HOP+WIN] for a in data]
        tic=time.perf_counter()
        step=detector.step(state,row['t_s'],chunks)
        times.append((time.perf_counter()-tic)*1000)
        assert step['alarm']==row['alarm'] and abs(step['score']-row['score'])<3e-4,(name,i,step,row)
    none=detector.step(state,24.5,[None]*3)
    assert none['state']=='BLIND' and not none['alarm']
    one=detector.step(state,25.,[chunks[0],None,None])
    assert one['state']=='DEGRADED' and one['arrays_used']==1
    if name!='pair':
        reset=detector.step(state,27.,chunks)
        fresh=detector.step(DecisionState(detector.config),27.,chunks)
        assert np.isclose(reset['score'],fresh['score'],atol=2e-4)
    results[name]=dict(changes=changes,median_ms=float(np.median(times[2:])),p95_ms=float(np.percentile(times[2:],95)))
    print(name,results[name],flush=True)
(D/'live.json').write_text(json.dumps(results,indent=2))
