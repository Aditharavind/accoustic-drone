"""Small acoustic heads. The input never contains distance, climate, or a paired control."""
import json
import numpy as np
import torch
from pathlib import Path
from acoustic_models import make
from skyear.hybrid import digest
from skyear.any_drone import AnyDrone,extract
from skyear.clean_presence import correction
from skyear.presence import WIN,HOP
from road_capped import merge
D=Path('runs/million_1218')
def read(p):return json.loads(p.read_text())
def load(k):
    cfg=read(D/k/'config.json')
    ckpt=D/k/'model.pt'
    assert cfg['kind']==k and cfg['sha256']==digest(ckpt)
    model=make(k)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    return model.eval(),cfg
class Heads:
    def __init__(self,keys):
        self.members=[load(k) for k in keys]
    @torch.inference_mode()
    def evidence(self,x,v):
        n=v.sum(-1)
        out=np.zeros(v.shape,dtype=float)
        if v.any():
            batch=torch.from_numpy(x[v].astype('f',copy=False))
            ys=[]
            for m,c in self.members:
                z=torch.cat([m(b) for b in batch.split(2048)]).numpy()
                low=c['traffic_floor']
                ys.append((z-low)/max(.6,c['traffic_high']-low))
            out[v]=np.mean(ys,axis=0)
        return np.divide(out.sum(-1),n,out=np.full(n.shape,np.nan),where=n>0)
class Compact(AnyDrone):
    """All boards keep their independent health masks. Uses the same decision state as the reference."""
    def __init__(self,keys,config):
        self.head=Heads(keys)
        self.config=config
    def combined(self,arrays,previous=()):
        n=max([0]+[1+(len(a)-WIN)//HOP for a in arrays if a is not None])
        v=np.zeros((n,3),bool)
        lost=np.ones(v.shape)
        x=np.zeros((*v.shape,126),'f')
        if not n:return np.zeros(0),v,lost,np.zeros(0)
        for j,a in enumerate(arrays):
            if a is None or len(a)<WIN:continue
            z,mask,gaps=extract(a)
            x[:len(z),j],v[:len(z),j],lost[:len(z),j]=z,mask,gaps
        penalty=correction(arrays,v)
        return self.config['threshold']+1.4*self.head.evidence(x,v),v,lost,penalty
