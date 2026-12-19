"""Trainable frequency filters, pooled spatial evidence and optional harmonic context."""
import numpy as np, torch
from torch import nn
from torch.nn import functional as fn
from fine import C,F,D
from skyear.hybrid import digest
def stage(a,b,k,s):
    return nn.Sequential(nn.Conv1d(a,b,k,stride=s,padding=(k-s)//2,bias=False),nn.BatchNorm1d(b),nn.SiLU())
class SpectrumNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('mean',torch.zeros(1,C,1))
        self.register_buffer('std',torch.ones(1,C,1))
        self.first=stage(C,24,8,4)
        self.band=nn.Sequential(stage(24,32,6,2),stage(32,32,5,1),stage(32,48,6,2),stage(48,48,5,1))
        # Frequency-dependent pattern plus a pitch-invariant pooled summary.
        n=48*6
        if kind=='harmonic':
            # Six harmonics per hypothesized blade-passage rate. No rate is output.
            grid=torch.logspace(np.log10(35),np.log10(1200),96)
            indices=(grid[None,:]*torch.arange(1,7)[:,None]/16-.5).round().long().clip(0,256)
            self.register_buffer('index',indices.flatten())
            self.reduce=stage(24,8,1,1)
            self.harm=nn.Sequential(stage(48,24,3,1),stage(24,32,5,1))
            n+=64
        self.head=nn.Sequential(nn.Linear(n,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.18),nn.Linear(48,1))
    def forward(self,x):
        z=((x-self.mean)/self.std).clamp(-6,6)
        a=self.first(z)
        b=self.band(a)
        pooled=[b.amax(-1),b.mean(-1),fn.avg_pool1d(b,16).flatten(1)]
        if self.kind=='harmonic':
            h=self.reduce(a)
            h=fn.pad(h,(0,1)).index_select(-1,self.index).reshape(len(x),48,96)
            h=self.harm(h)
            pooled.extend([h.amax(-1),h.mean(-1)])
        return self.head(torch.cat(pooled,1)).squeeze(-1)
def restore(kind):
    model=SpectrumNet(kind)
    model.load_state_dict(torch.load(D/(kind+'.pt'),map_location='cpu',weights_only=True))
    return model.eval()
@torch.inference_mode()
def scores(net,x):
    a=np.asarray(x).reshape(-1,C,F)
    return np.concatenate([net(torch.as_tensor(a[i:i+128],dtype=torch.float32,device=net.mean.device)).cpu().numpy() for i in range(0,len(a),128)]).reshape(x.shape[:-2])
