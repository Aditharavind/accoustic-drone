"""Traffic-aware experimental ensemble. Same decision state as the reference."""
import numpy as np
from scipy.special import logit
from skyear.physics_ensemble import PhysicsEnsemble,Committee,ensemble_score
from skyear.hybrid import Hybrid
from skyear.clean_presence import correction
from skyear.presence import WIN,HOP,array_scores
from skyear.any_drone import features

def merge(base,traffic,cfg,reference):
    # Clip the reference contribution so a saturated legacy classifier cannot dominate.
    mid=cfg['traffic_floor']
    scale=max(.6,cfg['traffic_high']-mid)
    threshold=reference['threshold']
    proposed=threshold+1.4*(traffic-mid)/scale+.35*np.clip(base-threshold,-2,2)
    # Only suppress the reference. Bound the change even on an outlier.
    return np.minimum(base,np.maximum(proposed,base-10.))

class Road(PhysicsEnsemble):
    def __init__(self,reference,cfg,committee=None):
        super().__init__(reference)
        self.road=committee if committee is not None else Committee(cfg)
        self.params=cfg
    def combined(self,arrays,previous=()):
        raw,v,lost=Hybrid.score(self,arrays)
        penalty=correction(arrays,v)
        if not len(raw):return raw,v,lost,penalty
        x=np.zeros((*v.shape,126),'f')
        for j,a in enumerate(arrays):
            for k in np.flatnonzero(v[:,j]):x[k,j]=features(a[k*HOP:k*HOP+WIN])
        aux=logit(np.clip(array_scores(self.aux,x,v),.005,.995))
        z=ensemble_score(raw,aux,self.committee.evidence(x,v),penalty,self.config,previous)
        return merge(z,self.road.evidence(x,v),self.params,self.config),v,lost,penalty
