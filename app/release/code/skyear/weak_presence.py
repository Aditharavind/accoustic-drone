"""Independent distant-source vote on top of the frozen six-model reference."""
import numpy as np
from scipy.special import logit
from .any_drone import features,fuse
from .hybrid import Hybrid,digest
from .clean_presence import correction
from .presence import array_scores,HOP,WIN
from .physics_ensemble import PhysicsEnsemble,ensemble_score
from .portable import BinaryForest

def load_weak(cfg):
    if digest(cfg['specialist'])!=cfg['specialist_sha256']:
        raise ValueError('Unexpected specialist checksum')
    if not 0<cfg['low']<cfg['high']<1:
        raise ValueError('Invalid control quantiles')
    return BinaryForest(cfg['specialist'])

def adjust(result,prob,penalty,cfg,previous=()):
    # Bounded counter-evidence below the control median region. Preserve machinery gating.
    norm=(prob-cfg['low'])/(cfg['high']-cfg['low'])
    clipped=np.where(np.isfinite(norm),np.clip(norm,-.75,1.),0.)
    return fuse(result+.65*np.minimum(0,clipped),clipped-.5,penalty,previous)

class WeakPresence(PhysicsEnsemble):
    def __init__(self,config,device='cpu'):
        super().__init__(config,device)
        self.specialist=load_weak(config)

    def combined(self,arrays,previous=()):
        raw,valid,lost=Hybrid.score(self,arrays)
        penalty=correction(arrays,valid)
        if not len(raw):
            return raw,valid,lost,penalty
        x=np.zeros((*valid.shape,126),dtype='f')
        for j,arr in enumerate(arrays):
            for i in np.flatnonzero(valid[:,j]):
                x[i,j]=features(arr[i*HOP:i*HOP+WIN])
        aux=logit(np.clip(array_scores(self.aux,x,valid),.005,.995))
        neural=self.committee.evidence(x,valid)
        base=ensemble_score(raw,aux,neural,penalty,self.config,previous)
        prob=array_scores(self.specialist,x,valid)
        return adjust(base,prob,penalty,self.config,previous),valid,lost,penalty
