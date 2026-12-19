"""Causal time attention for up to seven overlapping windows (5 seconds)."""
import json
from pathlib import Path
import torch,numpy as np
from torch import nn
from acoustic_models import make
from skyear.hybrid import digest
D=Path('runs/temporal_1218')
OLD=Path('runs/million_1218')
LENGTH=7
class Temporal(nn.Module):
    def __init__(self,init=False):
        super().__init__()
        self.frame=make('mlp')
        self.spectral=make('transformer')
        if init:
            for name,child in [('mlp',self.frame),('transformer',self.spectral)]:
                p=OLD/name/'model.pt'
                assert digest(p)==json.loads((p.parent/'config.json').read_text())['sha256']
                child.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        self.spectral.requires_grad_(False)
        self.spectral.eval()
        self.project=nn.Sequential(nn.Linear(38,48),nn.LayerNorm(48))
        self.pos=nn.Parameter(torch.randn(1,LENGTH,48)*.08)
        self.time=nn.TransformerEncoderLayer(48,4,96,dropout=.15,batch_first=True,norm_first=True,activation='gelu')
        self.output=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,1))
        self.register_buffer('future',torch.ones(LENGTH,LENGTH,dtype=torch.bool).triu(1))
    def train(self,mode=True):
        super().train(mode)
        self.spectral.eval()
        return self
    def forward(self,x,frozen=None):
        # x is [sequences, time, features]. Each variant is a separate batch item.
        steps=x.shape[1]
        if not 1<=steps<=LENGTH:raise ValueError('Invalid temporal length')
        if frozen is None:frozen=self.spectral(x)
        hidden=self.frame.layers[:-1](((x-self.frame.center)/self.frame.scale).clamp(-6,6))
        local=self.frame.layers[-1](hidden).squeeze(-1)
        tokens=self.project(torch.cat([hidden,local.unsqueeze(-1),frozen.unsqueeze(-1)],-1))
        y=self.time(tokens+self.pos[:,:steps],src_mask=self.future[:steps,:steps])
        return .5*(local+frozen)+self.output(y).squeeze(-1)
def restore(folder=D):
    cfg=json.loads((folder/'config.json').read_text())
    assert digest(folder/'model.pt')==cfg['sha256']
    net=Temporal()
    net.load_state_dict(torch.load(folder/'model.pt',weights_only=True,map_location='cpu'))
    return net.eval(),cfg
def read_groups(start,end):
    clips=[];meta=[]
    for i in range(start,end):
        with np.load(D/'blocks'/f'{i:03d}.npz') as f:
            clips.append(f['x'])
            meta.extend(json.loads(str(f['meta'])))
    return torch.from_numpy(np.concatenate(clips)),meta
def real_sequences():
    from any_mix import SPLIT,OUT
    from night_mix import NEW
    clips=[];labels=[];weights=[]
    for sid in SPLIT['train']+NEW+['check_2']:
        site=sid=='check_2'
        p=Path('runs/traffic_1218/data/check_2.npz') if site else OUT/'features'/(sid+'.npz')
        rows=[]
        with np.load(p) as f:
            n=27 if site else len(f['x'])
            x,v=f['x'][:n],f['valid'][:n]
            for board in range(3):
                for i in range(n-LENGTH+1):
                    if v[i:i+LENGTH,board].all():rows.append(x[i:i+LENGTH,board])
        if rows:
            clips.extend(rows)
            labels.extend([int('__drone__' in sid or sid in NEW)]*len(rows))
            weights.extend([(2 if site or sid in NEW else 1)/len(rows)]*len(rows))
    y=torch.tensor(labels,dtype=torch.float32)
    w=torch.tensor(weights,dtype=torch.float32)
    for k in (0,1):w[y==k]/=w[y==k].sum()
    return torch.from_numpy(np.stack(clips)),y,w
