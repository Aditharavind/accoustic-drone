import time,json
import numpy as np,torch
from sequential import Sequence as Detector
from reject_net import DEST as D
from skyear.clean_presence import DecisionState
from skyear.presence import WIN,HOP

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
with np.load('runs/climate_1218/demo/construction.npz') as f:data=f['audio'].astype('f')
results={}
for name in ['confirm','sequence','guarded']:
    detector=Detector(name)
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
        assert step['alarm']==row['alarm'] and step['alarm_onset']==row['alarm_onset'] and abs(step['score']-row['score'])<3e-4,(name,i,step,row)
    none=detector.step(state,24.5,[None]*3)
    assert none['state']=='BLIND' and not none['alarm']
    one=detector.step(state,25.,[chunks[0],None,None])
    assert one['state']=='DEGRADED' and one['arrays_used']==1
    reset=detector.step(state,27.,chunks)
    fresh=detector.step(DecisionState(detector.config),27.,chunks)
    assert np.isclose(reset['score'],fresh['score'],atol=2e-4)
    # If only one board drops out, use the prior pair, then restart full voting.
    one=detector.step(state,27.5,[chunks[0],None,None])
    two=detector.step(state,28.,[chunks[0],chunks[1],None])
    assert one['state']==two['state']=='DEGRADED'
    full=detector.step(state,28.5,chunks)
    assert full['state']=='OK' and not full['alarm'] and np.isclose(full['score'],fresh['score'],atol=2e-4)
    state.reset()
    bad=detector.step(state,29.,[np.full_like(chunks[0],np.nan)]*3)
    assert bad['state']=='BLIND' and not bad['alarm']
    results[name]=dict(changes=changes,median_ms=float(np.median(times[2:])),p95_ms=float(np.percentile(times[2:],95)))
    print(name,results[name],flush=True)
(D/'seq_live.json').write_text(json.dumps(results,indent=2))
