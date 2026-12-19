"""Compare local spectral structure and coherence in two non-overlapping windows."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from skyear.hybrid import digest
from spectrum_net import stage
ROOT=Path('runs/presence_1218')
GAP=6
class DifferenceCNN(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('mean',torch.zeros(1,16,1))
        self.register_buffer('std',torch.ones(1,16,1))
        self.encoder=nn.Sequential(stage(48,40,8,4),stage(40,48,6,2))
        self.context=nn.Sequential(stage(48,48,5,1),stage(48,64,6,2),stage(64,64,5,1))
        self.regions=nn.Linear(64*6,64)
        self.scorer=nn.Sequential(nn.LayerNorm(64+96),nn.SiLU(),nn.Dropout(.2),nn.Linear(160,1))
        if mode=='harmonics':
            hz=torch.logspace(np.log10(32),np.log10(850),128)
            grid=(hz[None,:]*torch.arange(1,7)[:,None]/32-.5).round().long().clip(0,128)
            self.register_buffer('positions',grid.flatten())
            self.reduce=stage(48,12,1,1)
            self.harmonic=nn.Sequential(stage(72,48,3,1),stage(48,48,5,1))
    def forward(self,older,newer):
        a=((older-self.mean)/self.std).clamp(-6.,6.)
        b=((newer-self.mean)/self.std).clamp(-6.,6.)
        x=self.encoder(torch.cat([a,b,(b-a).clamp(-6.,6.)],1))
        y=self.context(x)
        summary=self.regions(torch.cat([y.mean(-1),y.amax(-1),F.avg_pool1d(y,16).flatten(1)],1))
        if self.mode=='harmonics':
            x=F.pad(self.reduce(x),(0,1)).index_select(-1,self.positions).reshape(len(x),72,128)
            x=self.harmonic(x)
        return self.scorer(torch.cat([summary,x.amax(-1),x.mean(-1)],1)).squeeze(-1)
@torch.inference_mode()
def score(net,a,b):
    scores=[]
    for i in range(0,len(a),128):
        args=[torch.as_tensor(u[i:i+128],dtype=torch.float32,device=net.mean.device) for u in (a,b)]
        scores.append(net(*args).cpu().numpy())
    return np.concatenate(scores)
def restore(mode):
    net=DifferenceCNN(mode)
    net.load_state_dict(torch.load(ROOT/(mode+'.pt'),map_location='cpu',weights_only=True))
    return net.eval()
