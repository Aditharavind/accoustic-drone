"""Binary, causal detector with reference windows and explicit stream boundaries."""
import json
from collections import deque
from arrival import GAP,ROOT,digest,restore,score,np
from filtered import Detector as Baseline,DecisionState
from fine import WIN,FS,HOP
def read(p):return json.loads(p.read_text())
def models():
    record=read(ROOT/'fit.json')
    out=[]
    for name in ('local','harmonics'):
        if digest(ROOT/(name+'.pt'))!=record[name]['sha256']:raise ValueError('Bad checkpoint for '+name)
        out.append(restore(name))
    return out
def raw(nets,a,b):
    return np.stack([score(model,a,b) for model in nets],-1)
def mix(values,cfg):
    return values[...,0]*cfg['alpha']+values[...,1]*(1-cfg['alpha'])
class Detector(Baseline):
    def __init__(self,profile='baseline'):
        if profile not in ('baseline','candidate','sensitive'):raise ValueError('Invalid profile')
        super().__init__('balanced')
        self.profile=profile
        if profile!='baseline':
            self.nets=models()
            self.rule=read(ROOT/'settings.json')[profile]
    def update(self,state,t,v):
        gap=state.previous is None or not 0<t-state.stamp<.95
        if gap or not hasattr(state,'recent'):
            state.recent=deque(maxlen=GAP)
            state.changes=deque(maxlen=3)
            state.published=False
            state.run=0
        row=super().update(state,t,v)
        base=bool(row['alarm'])
        row['baseline']=base
        row['added']=False
        if self.profile=='baseline':return row
        good=row['state']=='OK'
        if not good:
            state.recent.clear()
            state.changes.clear()
            state.run=0
        else:
            state.run=state.run+1 if base else 0
            if len(state.recent)==GAP:
                z=raw(self.nets,state.recent[0][None],v['fine'][None])[0]
                if not np.isfinite(z).all():raise FloatingPointError('Non-finite change score')
                state.changes.append(float(mix(z,self.rule))>self.rule['threshold'])
            state.recent.append(v['fine'].copy())
            confirmed=sum(state.changes)>=2
            row['alarm']=bool(confirmed or (base and (state.published or state.run>=self.rule['consecutive'])))
            row['added']=bool(row['alarm'] and not base)
        row['alarm_onset']=bool(row['alarm'] and not state.published)
        state.published=row['alarm']
        return row
