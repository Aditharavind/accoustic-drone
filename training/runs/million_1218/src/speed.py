"""Controlled single-stream timing on the server. Operating-point evidence uses separate replays."""
import json,time,torch
import numpy as np
from pathlib import Path
from compact import D,Heads,Compact,load,read
from joint import Joint
from skyear.clean_presence import DecisionState
from skyear.physics_ensemble import PhysicsEnsemble
from road_capped import Road
from skyear.presence import WIN,HOP
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
def timing(times):
    return dict(median_ms=round(float(np.median(times)),4),p95_ms=round(float(np.percentile(times,95)),4),samples=len(times))
def summary():
    ref=read(Path('runs/physics/config.json'))
    c=read(Path('runs/climate_1218/config.json'))
    models={'reference':PhysicsEnsemble(ref),'joint':Road(ref,c)}
    models['joint'].road=Joint(c)
    for k in ('mlp','transformer','pair'):
        keys=[k] if k!='pair' else ['mlp','transformer']
        models[k]=Compact(keys,ref)
    with np.load('runs/climate_1218/demo/construction.npz') as f:data=f['audio'].astype('f')
    windows=[[a[i*HOP:i*HOP+WIN] for a in data] for i in range(30)]
    report={}
    with torch.inference_mode():
        for k in ('plain','mlp','transformer'):
            model,cfg=load(k)
            batch=torch.randn(3,126)
            times=[]
            for i in range(420):
                t=time.perf_counter()
                model(batch)
                times.append(1e3*(time.perf_counter()-t))
            report[k]=dict(head=timing(times[20:]),parameters=cfg['parameter_count'])
    states={k:DecisionState(ref) for k in models}
    for model in models.values():model.step(DecisionState(ref),0.,windows[0])
    rows={k:[] for k in models}
    ms={k:[] for k in models}
    for i,a in enumerate(windows):
        for k,model in models.items():
            t=time.perf_counter()
            row=model.step(states[k],2+i*.5,a)
            ms[k].append(1000*(time.perf_counter()-t))
            rows[k].append(row)
    for k,model in models.items():
        report.setdefault(k,{})['full']=timing(ms[k])
        if k in ('mlp','transformer','pair'):
            batch=list(model.replay([a[:29*HOP+WIN] for a in data]))
            assert len(batch)==30
            assert all(abs(a['score']-b['score'])<2e-4 and a['alarm']==b['alarm'] for a,b in zip(batch,rows[k]))
            lost=model.step(states[k],18,[None,None,None])
            assert not lost['alarm'] and lost['state']=='BLIND'
    print(report,flush=True)
    (D/'timing.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':summary()
