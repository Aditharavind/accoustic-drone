"""Score fusion and causal five-second presence test, with a separate missing-array fallback."""
from collections import deque
import numpy as np
from fine import D,WIN,HOP,FS,extract
from spectrum_net import restore,scores,digest
from balanced import Detector as Earlier,read
from fusion import advance,DecisionState
from spatial import compute
KINDS=['spectral','harmonic']
class Engines:
    def __init__(self):
        self.old=Earlier(True)
        self.nets=[restore(k) for k in KINDS]
    def predict(self,v):
        v=dict(v)
        shape=v['valid'].shape[:-1]
        z={k:v[k].reshape(-1,*v[k].shape[len(shape):]) for k in ['x','valid','gaps','penalty','spatial']}
        y,r,m,g,p=self.old.predict(z)
        estimates=[y]+[scores(net,v['fine']).ravel() for net in self.nets]
        return dict(pred=np.column_stack(estimates).reshape(*shape,3),r=r.reshape(shape),valid=v['valid'],gaps=v['gaps'],penalty=v['penalty'])
def mix(pred,cfg):
    return ((pred-cfg['mean'])/cfg['scale']).clip(-6.,7.)@np.asarray(cfg['weights'])
def decision(state,t,z,r,m,g,p,cfg):
    old_cut=cfg['old_threshold']
    full=bool(m.all())
    if not hasattr(state,'backup'):
        state.backup=DecisionState(dict(threshold=old_cut,alpha=1.))
    # Respect a reset requested by the receiver, even if audio has just returned.
    if state.previous is None or not 0<t-state.stamp<.95:
        state.reset()
        state.backup.reset()
        state.trail=deque(maxlen=7)
        state.output=False
        state.full=full
    backup=advance(state.backup,t,z[0],r,m,g,p,'kalman')
    if not m.any():
        state.reset()
        state.output=False
        return backup
    if full!=state.full:
        state.reset()
        state.trail.clear()
        state.full=full
    # Scores of the two paths have different units. Never carry one into the other.
    if not full:
        state.stamp=t
        state.previous=0.
        row=backup
    else:
        y=float(mix(z,cfg))
        row=advance(state,t,y,r,m,g,p*cfg['penalty_weight'],'kalman')
        if row['score'] is None:
            state.reset()
            state.output=False
            return row
        state.trail.append(y-float(np.median(state.penalties)))
        if len(state.trail)==7 and cfg['long']:
            # Separate moderate persistent evidence from brief high scores.
            rolling=(sum(state.trail)-max(state.trail)-min(state.trail))/5
            row['alarm']=bool(row['alarm'] or rolling>cfg['long_threshold'])
    if cfg.get('preserve') and backup['alarm']:
        row['alarm']=True
    row['alarm_onset']=bool(row['alarm'] and not state.output)
    state.output=bool(row['alarm'])
    return row
def replay_scores(v,cfg):
    state=DecisionState(cfg)
    return [decision(state,(WIN+i*HOP)/FS,z,r,m,g,p,cfg) for i,(z,r,m,g,p) in
            enumerate(zip(*(v[k] for k in ['pred','r','valid','gaps','penalty']),strict=True))]
class Detector:
    def __init__(self,profile='selected'):
        info=read(D/'config.json')
        if any(digest(D/(k+'.pt'))!=expected for k,expected in info['sha256'].items()):
            raise ValueError('Spectral checkpoint mismatch')
        self.config=info[profile]
        self.eng=Engines()
        if self.eng.old.config['threshold']!=self.config['old_threshold']:raise ValueError('Earlier calibration mismatch')
    def obs(self,arrays):
        v=compute(arrays)
        if not len(v['valid']):return None
        v['fine']=extract(arrays,v['valid']).astype('e')
        return self.eng.predict(v)
    def replay(self,arrays):
        data=self.obs(arrays)
        if data is None:
            yield dict(state='BLIND',alarm=False,alarm_onset=False,reason='No complete window')
        else:yield from replay_scores(data,self.config)
    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(a is not None and a.shape!=(WIN,9) for a in arrays):
            raise ValueError('Expected three [32000,9] arrays or None')
        v=self.obs(arrays)
        if v is None:
            state.reset()
            return dict(t_s=t,state='BLIND',arrays_used=0,alarm=False,alarm_onset=False,score=None)
        return decision(state,t,*(v[k][0] for k in ['pred','r','valid','gaps','penalty']),self.config)
