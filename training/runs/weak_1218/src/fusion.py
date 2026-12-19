"""Presence-only array ensemble with an adaptive causal scalar Kalman filter."""
from pathlib import Path
import numpy as np
from compact import Heads,read
from spatial import D,compute,WIN,HOP,FS
from skyear.physics_ensemble import Committee
from skyear.clean_presence import DecisionState
from skyear.hybrid import digest

class Encoder:
    def __init__(self):
        self.pair=Heads(['mlp','transformer'])
        self.cfg=read(Path('runs/traffic_1218/config.json'))
        self.traffic=Committee(self.cfg)
    def encode(self,row):
        m=row['valid'].reshape(-1,3)
        x=row['x'].reshape(-1,3,126)
        a=x.reshape(-1,1,126)
        b=m.reshape(-1,1)
        pair=self.pair.evidence(a,b).reshape(-1,3)
        road=self.traffic.evidence(a,b).reshape(-1,3)
        road=(road-self.cfg['traffic_floor'])/max(.6,self.cfg['traffic_high']-self.cfg['traffic_floor'])
        count=m.sum(1).clip(min=1)
        feats=[]
        spreads=[]
        for z in [pair,road]:
            z=np.where(m,z,0.)
            mu=z.sum(1)/count
            sd=np.sqrt((m*(z-mu[:,None])**2).sum(1)/count)
            spreads.append(sd)
            feats.extend([mu,sd,np.where(m,z,mu[:,None]).min(1),np.where(m,z,mu[:,None]).max(1)])
        avg=(x*m[:,:,None]).sum(1)/count[:,None]
        h=np.column_stack([*feats,avg,row['spatial'].reshape(-1,150)])
        assert np.isfinite(h).all()
        # Observation variance increases with disagreement, loss and missing boards.
        r=1.+np.clip(np.mean(spreads,axis=0),0,2)+.7*(3-count)+5*(m*row['gaps'].reshape(-1,3)).sum(1)/count
        return h,r

def logits(h,model,key):
    coef=model[key+'_coef']
    z=(h[:,:len(coef)]-model[key+'_mean'])/model[key+'_std']
    return z.clip(-5,5)@coef+model[key+'_bias']

def advance(state,t,y,r,m,g,p,mode):
    count=int(m.sum())
    if not count or not np.isfinite([y,r,p]).all():
        state.reset()
        return dict(t_s=t,state='BLIND',arrays_used=0,alarm=False,alarm_onset=False,score=None,vote=None)
    if state.previous is not None and not 0<t-state.stamp<.95:state.reset()
    state.stamp=t
    state.penalties.append(float(p))
    obs=float(y)-float(np.median(state.penalties))
    if state.previous is None:
        state.var=r
        score=obs
    elif mode=='kalman':
        pred=state.var+.18
        k=pred/(pred+r)
        state.var=(1-k)*pred
        score=state.previous+k*(obs-state.previous)
    else:
        score=.75*state.previous+.25*obs
    state.previous=float(score)
    state.history.append(float(score))
    # Third highest score in the last five available updates.
    vote=sorted(list(state.history)[-5:])[-3] if len(state.history)>=3 else None
    active=vote is not None and vote>state.threshold
    onset=active and not state.active
    state.active=active
    return dict(t_s=t,state='OK' if count==3 and g.max()<=.01 else 'DEGRADED',arrays_used=count,
        alarm=active,alarm_onset=onset,score=float(score),vote=vote)

def series(y,r,m,g,p,threshold,mode='kalman'):
    state=DecisionState(dict(threshold=threshold,alpha=1.))
    for i,item in enumerate(zip(y,r,m,g,p,strict=True)):
        yield advance(state,(WIN+i*HOP)/FS,*item,mode)

class Detector:
    def __init__(self):
        self.config=read(D/'config.json')
        path=D/'fusion.npz'
        if self.config['sha256']!=digest(path):raise ValueError('Fusion weights failed integrity check')
        self.encoder=Encoder()
        with np.load(path) as f:self.model=dict(f)
    def predict(self,v):
        h,r=self.encoder.encode(v)
        y=logits(h,self.model,self.config['key'])
        # With missing inputs the three-board spatial statistics are unreliable.
        y=np.where(v['valid'].all(-1),y,logits(h,self.model,'base')+self.config['offset'])
        return y,r,v['valid'],v['gaps'],v['penalty']
    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(a is not None and a.shape!=(WIN,9) for a in arrays):
            raise ValueError('Expected three [32000,9] arrays or None')
        v=compute(arrays)
        if not len(v['valid']):return advance(state,t,0,1,np.zeros(3,bool),np.ones(3),0,'kalman')
        return advance(state,t,*(z[0] for z in self.predict(v)),'kalman')
    def replay(self,arrays):
        v=compute(arrays)
        if not len(v['valid']):
            yield dict(state='BLIND',alarm=False,alarm_onset=False,reason='No complete window')
            return
        yield from series(*self.predict(v),self.config['threshold'])
