"""Compare identical audio and receiver update order across all profiles."""
import json,time,csv
from pathlib import Path
from online import *
from integrate import Engines,replay_scores
from any_mix import SPLIT
import torch
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
K=Path('runs/kalman_1218')
def data(p):
    with np.load(p) as f:return dict(f)
def archive(p):
    v=data(p)
    a=data(K/'cache'/p.name)
    assert np.array_equal(v['valid'],a['valid'])
    return dict(a,fine=v['fine'])
modes=('previous','snapshot','current')
def assess(dataset,runs):
    n=len(runs)
    q={}
    for k in modes:
        r=[row[k] for row in runs]
        t={}
        for j,label in enumerate(['weak','equal']):
            times=[a['delay'][j] for a in r if a['delay'][j] is not None]
            t[label]=dict(detected=len(times),median_delay=float(np.median(times)) if times else None)
        q[k]=dict(n=n,controls=sum(a['control'] for a in r),**t)
    return q
class Bench:
    def __init__(self):
        self.classifiers={name:load_model(name) for name in modes[1:]}
        self.eng=Engines()
        self.cfg=read(D/'config.json')['selected']
    def run(self,v,verify=False):
        shape=v['valid'].shape
        n=shape[-2]
        z=self.eng.predict(v)
        seq={k:a.reshape(-1,n,*a.shape[len(shape)-1:]) for k,a in z.items()}
        seq['fine']=v['fine'].reshape(-1,n,16,1024)
        good=seq['valid'].all(-1)&(seq['gaps'].max(-1)<=.01)
        pairs=np.lib.stride_tricks.sliding_window_view(good,LAG+1,axis=1).all(-1) if n>LAG else np.zeros((len(good),0),bool)
        out={k:np.zeros_like(good) for k in modes}
        for i in range(len(good)):
            inp={k:a[i] for k,a in seq.items()}
            out['previous'][i]=[row['alarm'] for row in replay_scores(inp,self.cfg)]
        if pairs.any():
            fine=seq['fine']
            delta=vectors(fine[:,:-LAG][pairs],fine[:,LAG:][pairs])
        for name,(model,cut) in self.classifiers.items():
            hot=np.zeros_like(good)
            if pairs.any():hot[:,LAG:][pairs]=model.score(delta)>cut
            # Clear votes on every gap, only use valid adjacent comparisons.
            state=np.zeros(len(good),int)
            for i in range(n):
                state=np.where(good[:,i],(state*2+hot[:,i])%8,0)
                out[name][:,i]=out['previous'][:,i]|np.isin(state,[3,5,6,7])
            assert (out[name]|~out['previous']).all()
            if verify:
                s=DecisionState(self.cfg)
                for j in range(n):
                    obs={k:a[0,j] for k,a in seq.items()}
                    row=update(s,2+j/2,obs,self.cfg,model,cut)
                    assert row['alarm']==out[name][0,j],(name,j,row)
        return {k:y.reshape(*shape[:-1]) for k,y in out.items()}
