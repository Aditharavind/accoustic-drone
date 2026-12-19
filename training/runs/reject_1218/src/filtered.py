"""Causal traffic-only model above the existing presence decision. No new alert path."""
from online import Detector as Prior,update as prior_update,read,digest,DecisionState,WIN,HOP,FS
from reject_net import load,logits,DEST,margin
from collections import deque
import numpy as np

def history_score(z,ok):
    # Require three consecutive clean updates. Allow the current strong drone to break through.
    assert z.shape==ok.shape
    out=np.full(z.shape,-np.inf,dtype='f')
    if z.shape[-1]>=3:
        view=np.lib.stride_tricks.sliding_window_view
        median=np.median(view(z,3,axis=-1),axis=-1)
        clean=view(ok,3,axis=-1).all(-1)
        out[...,2:]=np.where(clean,np.minimum(median,z[...,2:]+1.),-np.inf)
    return out

class Detector(Prior):
    def __init__(self,profile='balanced'):
        super().__init__('current')
        cfg=read(DEST/'config.json')
        if digest(DEST/'traffic.pt')!=cfg['sha256']:raise ValueError('Traffic model checksum mismatch')
        self.reject=load()
        self.limit=float(cfg[profile]['cut'])
    def obs(self,arrays):
        v=super().obs(arrays)
        if v is not None:v['margin']=margin(logits(self.reject,v['fine']))
        return v
    def update(self,state,t,v):
        reset=state.previous is None or not 0<t-state.stamp<.95
        if reset or not hasattr(state,'interference'):
            state.interference=deque(maxlen=3)
            state.emitted=False
        row=prior_update(state,t,v,self.config,self.forest,self.cut)
        if row['state']=='OK' and np.isfinite(v['margin']):
            state.interference.append(float(v['margin']))
        else:state.interference.clear()
        veto=len(state.interference)==3 and min(sorted(state.interference)[1],state.interference[-1]+1.)>self.limit
        row['suppressed']=bool(row['alarm'] and veto)
        row['alarm']=bool(row['alarm'] and not veto)
        row['alarm_onset']=row['alarm'] and not state.emitted
        state.emitted=row['alarm']
        return row
    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(a is not None and a.shape!=(WIN,9) for a in arrays):raise ValueError('Expected three [32000,9] arrays or None')
        v=self.obs(arrays)
        if v is None:
            state.reset()
            return dict(t_s=t,state='BLIND',arrays_used=0,alarm=False,alarm_onset=False,score=None)
        return self.update(state,t,{k:a[0] for k,a in v.items()})
    def replay(self,arrays):
        v=self.obs(arrays)
        if v is None:
            yield dict(state='BLIND',alarm=False,alarm_onset=False,reason='No complete window')
            return
        state=DecisionState(self.config)
        for i in range(len(v['valid'])):
            yield self.update(state,(WIN+i*HOP)/FS,{k:a[i] for k,a in v.items()})
