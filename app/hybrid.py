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
    """Fuse evidence while respecting the traffic veto. Traffic and Field can filter reference hits."""
    def __init__(self,root,detector,traffic=False,field=False):
        self.field=None
        self.use_field=field
        if not traffic:
            try:
                from field_model import FieldModel
                self.field=FieldModel(root)
            except Exception:
                if field:raise
                # A missing comparison model must leave the previous preset usable.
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
        self.comparison=deque(maxlen=3)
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
        sample=features(self.history)
        # Save the inputs required to evaluate revised fusion rules against observer marks.
        if not np.isfinite(sample).all():
            raise ValueError('Fusion inputs are invalid')
        row['fusion_inputs']=sample.tolist()
        value=float(support(self.config,sample))
        threshold=self.config['threshold']
        if not self.traffic:
            row['original_fusion_score']=round(value,5)
        if getattr(self,'field',None) is not None:
            # Evaluate both rules on identical input without two audio pipelines.
            try:
                tree=self.field.score(sample)
                field_score=value*(1-self.field.weight)+tree*self.field.weight
            except Exception:
                if self.use_field:raise
                self.field=None
            else:
                row['field_tree_score']=round(tree,5)
                row['field_score']=round(field_score,5)
                if row.get('traffic_veto') or row.get('traffic_suppressed'):
                    self.comparison.clear()
                else:
                    self.comparison.append((value>threshold,field_score>self.field.threshold,tree))
                gated=bool(self.comparison and max(pair[2] for pair in self.comparison)<=self.field.floor)
                for i,key in enumerate(('hybrid_present','field_present')):
                    votes=[pair[i] for pair in self.comparison]
                    reference=row['drone_present'] and not (i==1 and gated)
                    row[key]=bool(reference or (sum(votes)>=self.config['votes'] and votes[-1]))
                if self.use_field:
                    value=field_score
                    threshold=self.field.threshold
        if not np.isfinite(value):
            raise ValueError('Fusion score is invalid')
        if row.get('traffic_veto') or row.get('traffic_suppressed'):
            self.votes.clear()
            self.recent.clear()
        else:
            self.recent.append(value)
            self.votes.append(value>threshold)
        confirmed=sum(self.votes)>=self.config['votes'] and bool(self.votes[-1])
        boost=bool(confirmed and not row['drone_present'])
        noise=bool(self.traffic and self.recent and max(self.recent)<=self.config['support_floor'])
        if getattr(self,'use_field',False):noise=gated
        active=bool(confirmed or (row['drone_present'] and not noise))
        row['hybrid_suppressed']=bool(row['drone_present'] and not active)
        row.update(fusion_score=round(value,5),fusion_confirmed=bool(confirmed),
                   additional_detection=boost,alarm_onset=active and not self.active,drone_present=active)
        if not self.traffic and not getattr(self,'use_field',False):
            row['hybrid_present']=active
        self.active=active
