"""Presence ensemble with three feature networks, a CNN and two forests."""
import numpy as np
import torch
from torch import nn
from scipy.special import logit

from .any_drone import AnyDrone, features, fuse
from .hybrid import Hybrid,digest
from .clean_presence import correction
from .presence import array_scores,WIN,HOP


class EvidenceNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('center',torch.zeros(126))
        self.register_buffer('scale',torch.ones(126))
        self.layers=nn.Sequential(nn.Linear(126,width),nn.LayerNorm(width),nn.SiLU(),
                                  nn.Dropout(.12),nn.Linear(width,width//2),nn.SiLU(),
                                  nn.Linear(width//2,1))

    def forward(self,x):
        return self.layers(((x-self.center)/self.scale).clamp(-6,6)).squeeze(-1)


class Committee:
    def __init__(self,cfg):
        self.models=[]
        if len(cfg['networks'])!=3 or len({s['sha256'] for s in cfg['networks']})!=3:
            raise ValueError('Expected three distinct networks')
        for entry in cfg['networks']:
            if digest(entry['path'])!=entry['sha256']:
                raise ValueError('Checkpoint mismatch')
            model=EvidenceNet(entry['width'])
            model.load_state_dict(torch.load(entry['path'],map_location='cpu',weights_only=True))
            self.models.append(model.eval())

    @torch.inference_mode()
    def evidence(self,x,valid):
        scores=np.zeros(valid.shape)
        if valid.any():
            tensor=torch.as_tensor(x[valid],dtype=torch.float32)
            # Median between independently initialized networks, mean over usable plates.
            scores[valid]=torch.stack([m(tensor) for m in self.models]).median(0).values.numpy()
        return np.divide(scores.sum(-1),valid.sum(-1),out=np.full(valid.shape[:-1],np.nan),where=valid.any(-1))


def ensemble_score(primary,aux,neural,penalty,cfg,previous=()):
    base=fuse(primary,aux,penalty,previous)
    # The generator guard applies to positive contributions from both branches.
    support=(neural-cfg['neural_floor'])/cfg['neural_scale']
    adjusted=fuse(base,support-.5,penalty,previous)
    if 'negative_floor' in cfg:
        # Apply a bounded deduction only if the forest and the committee both
        # favor background. The scale is fixed by the noise validation set.
        doubt=np.clip((cfg['negative_floor']-neural)/cfg['negative_scale'],0.,1.)
        adjusted-=.65*doubt*np.clip(-aux,0.,1.)
    return adjusted


class PhysicsEnsemble(AnyDrone):
    def __init__(self,config,device='cpu'):
        super().__init__(config,device)
        self.committee=Committee(config)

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
        return ensemble_score(raw,aux,neural,penalty,self.config,previous),valid,lost,penalty
