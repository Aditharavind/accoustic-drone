"""Decision state for the calibrated acoustic sequence verifier."""
import numpy as np
from collections import deque
from sequence_net import Verifier,embedding
from filtered import Detector as First,read,DEST,digest,prior_update
from online import Detector as Prior

def two_of_three(z):
    # No history carried across unavailable comparisons.
    safe=np.where(np.isfinite(z),z,-np.inf)
    pad=np.pad(safe,[(0,0)]*(z.ndim-1)+[(2,0)],constant_values=-np.inf)
    p,q=pad[...,1:-1],pad[...,:-2]
    return np.where(np.isfinite(z)&np.isfinite(p),np.maximum(np.minimum(safe,p),np.minimum(np.maximum(safe,p),q)),-np.inf)
def apply_rule(prior,s,cut):
    return (prior&(~np.isfinite(s)|(s>cut['low']))) | (two_of_three(s)>cut['high'])
def bounded(prior,s,cut):
    # A continuous prior alarm can be delayed by at most two 0.5 s updates.
    y=np.zeros_like(prior)
    length=np.zeros(prior.shape[:-1],dtype=int)
    for t in range(y.shape[-1]):
        a=prior[...,t]
        length=np.where(a,length+1,0)
        y[...,t]=a&((length>=3)|~np.isfinite(s[...,t])|(s[...,t]>cut['low'])|y[...,t-1])
    return y
class Sequence(First):
    def __init__(self,profile='sequence'):
        super().__init__('balanced')
        self.verifier=Verifier(detector=self)
        cfg=read(DEST/'sequence.json')
        if cfg['sha256']!=digest(DEST/'verifier.npz'):raise ValueError('Verifier calibration mismatch')
        self.guard=profile=='guarded'
        self.limits=cfg['confirm' if self.guard else profile]
    def obs(self,arrays):
        v=Prior.obs(self,arrays)
        if v is not None:v['neural']=self.verifier.encode(v['fine'],v['pred'][:,1:])
        return v
    def update(self,state,t,v):
        reset=state.previous is None or not 0<t-state.stamp<.95
        if reset or not hasattr(state,'triplet'):
            state.triplet=deque(maxlen=3)
            state.decisions=deque(maxlen=3)
            state.emitted=False
            state.prior_length=0
        row=prior_update(state,t,v,self.config,self.forest,self.cut)
        veto=extra=False
        if row['state']=='OK' and np.isfinite(v['neural']).all():
            state.triplet.append((v['fine'].copy(),v['neural'].copy()))
            if len(state.triplet)==3:
                x,h=[np.stack(a)[None] for a in zip(*state.triplet)]
                score=self.verifier.score(embedding(x,h))[0]
                state.decisions.append(score>self.limits['high'])
                veto=score<=self.limits['low']
                extra=sum(state.decisions)>=2
        else:
            state.triplet.clear()
            state.decisions.clear()
        if self.guard:
            state.prior_length=state.prior_length+1 if row['alarm'] else 0
            veto=veto and state.prior_length<3 and not state.emitted
            extra=False
        row['suppressed']=bool(row['alarm'] and veto and not extra)
        row['alarm']=bool((row['alarm'] and not veto) or extra)
        row['alarm_onset']=row['alarm'] and not state.emitted
        state.emitted=row['alarm']
        return row
def detector(profile):
    if profile=='prior':return Prior()
    if profile in ('strict','balanced'):return First(profile)
    return Sequence(profile)
