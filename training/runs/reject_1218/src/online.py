"""Background-referenced presence alongside the retained spectral ensemble."""
from collections import deque
import numpy as np
from difference import ROOT,LAG,Forest,vectors
from integrate import Detector as Spectrum,decision,read,digest,D,compute,extract,WIN,HOP,FS,DecisionState
def load_model(profile):
    cfg=read(ROOT/'config.json')[profile]
    if digest(ROOT/(profile+'.npz'))!=cfg['sha256']:raise ValueError('Invalid change model')
    return Forest(profile),cfg['cut']
def update(state,t,v,spectrum,forest,cut):
    full=bool(v['valid'].all())
    reset=state.previous is None or not 0<t-state.stamp<.95
    if reset:
        state.combined_active=False
    if reset or not full or not hasattr(state,'reference'):
        state.reference=deque(maxlen=LAG)
        state.extra=deque(maxlen=3)
    row=decision(state,t,*(v[k] for k in ['pred','r','valid','gaps','penalty']),spectrum)
    if full and row['state']=='OK':
        if len(state.reference)==LAG:
            z=vectors(state.reference[0][None],v['fine'][None])
            state.extra.append(bool(forest.score(z)[0]>cut))
        state.reference.append(v['fine'].copy())
    else:
        state.reference.clear()
        state.extra.clear()
    row['alarm']=bool(row['alarm'] or sum(state.extra)>=2)
    row['alarm_onset']=row['alarm'] and not state.combined_active
    state.combined_active=row['alarm']
    return row
class Detector(Spectrum):
    def __init__(self,profile='current'):
        super().__init__('selected')
        self.forest,self.cut=load_model(profile)
    def obs(self,arrays):
        v=compute(arrays)
        if not len(v['valid']):return None
        v['fine']=extract(arrays,v['valid']).astype('e')
        return dict(self.eng.predict(v),fine=v['fine'])
    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(a is not None and a.shape!=(WIN,9) for a in arrays):raise ValueError('Expected three [32000,9] arrays or None')
        v=self.obs(arrays)
        if v is None:
            state.reset()
            return dict(t_s=t,state='BLIND',arrays_used=0,alarm=False,alarm_onset=False,score=None)
        return update(state,t,{k:a[0] for k,a in v.items()},self.config,self.forest,self.cut)
    def replay(self,arrays):
        v=self.obs(arrays)
        if v is None:
            yield dict(state='BLIND',alarm=False,alarm_onset=False,reason='No complete window')
            return
        state=DecisionState(self.config)
        for i in range(len(v['valid'])):
            yield update(state,(WIN+i*HOP)/FS,{k:a[i] for k,a in v.items()},self.config,self.forest,self.cut)
