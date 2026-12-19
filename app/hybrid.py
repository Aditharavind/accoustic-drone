"""Causal SkyEar occupancy fusion. Only the acoustic measurements in the current session enter the model."""
import json
from collections import deque
from pathlib import Path
import numpy as np

def evidence(components, smoothed, margin, whine, change):
    q = np.clip(whine, 1e-4, 1-1e-4)
    w = np.log(q/(1-q))
    a,b,c = np.asarray(components,dtype=float)
    return np.array([a,b,c,smoothed,margin,w,min(b,c),min(w,b,c),
                     change[0],change[1],float(change[2])], dtype=np.float64)

def support(model, x):
    z = np.clip((x-np.asarray(model['mean']))/np.asarray(model['scale']),-4,4)
    return z @ np.asarray(model['weights']) + model['bias']

def features(buf):
    # One lagged reference interval and a trailing 1s trend, with no lookahead.
    now=buf[-1]
    prev=buf[-3] if len(buf)>=3 else buf[0]
    return np.concatenate([now,(now-prev)[:6]])

class Changes:
    def __init__(self,nets):
        self.nets=nets
        self.history=deque(maxlen=6)
    def step(self,frame):
        change=(0.,0.,0.)
        if len(self.history)==6:
            from engine import raw
            pair=raw(self.nets,self.history[0][None],frame[None])[0]
            change=(float(pair[0]),float(pair[1]),1.)
        self.history.append(frame.copy())
        return change
    def reset(self):
        self.history.clear()

class Fusion:
    """Fuse evidence while respecting the traffic veto. Only the optional Traffic preset can filter reference hits."""
    def __init__(self,root,detector,traffic=False):
        self.traffic=traffic
        self.recent=deque(maxlen=3)
        from engine import models
        self.detector=detector
        self.config=json.loads((Path(root)/'hybrid.json').read_text())
        assert self.config['version']==1 and len(self.config['weights'])==17
        self.changes=Changes(models())
        self.history=deque(maxlen=3)
        self.votes=deque(maxlen=3)
        self.reset()
    def reset(self):
        self.history.clear()
        self.changes.reset()
        self.votes.clear()
        self.recent.clear()
        self.last=None
        self.active=False
    def update(self,row,data,t):
        if self.last is None or abs(t-self.last-.5)>.01:
            self.reset()
        if row['state']!='OK' or data is None or row.get('whine_score') is None:
            self.reset()
            return
        self.last=t
        scores,spectrum,margin,level=data
        evidence_row=evidence(scores,level,margin,row['whine_score'],self.changes.step(spectrum))
        self.history.append(evidence_row)
        value=float(support(self.config,features(self.history)))
        if not np.isfinite(value):
            raise ValueError('Fusion score is invalid')
        if row.get('traffic_veto') or row.get('traffic_suppressed'):
            self.votes.clear()
            self.recent.clear()
        else:
            self.recent.append(value)
            self.votes.append(value>self.config['threshold'])
        confirmed=sum(self.votes)>=self.config['votes'] and bool(self.votes[-1])
        boost=bool(confirmed and not row['drone_present'])
        noise=bool(self.traffic and self.recent and max(self.recent)<=self.config['support_floor'])
        active=bool(confirmed or (row['drone_present'] and not noise))
        row['hybrid_suppressed']=bool(row['drone_present'] and not active)
        row.update(fusion_score=round(value,5),fusion_confirmed=bool(confirmed),
                   additional_detection=boost,alarm_onset=active and not self.active,drone_present=active)
        self.active=active
