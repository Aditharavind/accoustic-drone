"""Balanced physics-aware ablation on all original training groups and real array windows."""
import os,time,sys,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from acoustic_models import make

D=Path(os.getenv('SKY_DATA','runs/million_1218'))
DEVICE=os.getenv('SKY_DEVICE','cpu')
EPOCHS=14
BATCH=3072
FAMILY=['night_1218','physics','traffic_1218','climate_1218','million_1218']
def read(path):
    with np.load(path) as f:return {k:torch.from_numpy(f[k]) for k in f.files}
def load(split):
    rows=[read(D/f'{k}_{split}.npz') for k in FAMILY]
    x=torch.cat([r['x'] for r in rows])
    meta=torch.cat([r['meta'] for r in rows])
    # All groups get one visit per epoch. Cap the impact of the large night collection.
    mass=torch.cat([torch.full((len(row['x']),),p/len(row['x'])) for row,p in zip(rows,[.36,.10,.14,.13,.27])])
    return x.to(DEVICE),meta.to(DEVICE),(mass*len(x)).to(DEVICE)
def loss(z,m,w,enable):
    neg,far,near=z.unbind(-1)
    snr=m[:,:2]
    audible=((snr+29)/19).clamp(.025,1.)
    # Same source mixture, gains and interferers in each triplet. The measured
    # SNR change includes atmospheric absorption and free-field spreading.
    drop=snr[:,1]-snr[:,0]
    free=20*torch.log10(m[:,3]/m[:,2])
    margin=((.65*drop+.35*free)/20).clamp(.08,1.6)
    false=F.softplus(neg)
    pos=F.softplus(-z[:,1:])*audible
    cls=((false+.97*pos[:,0]+.45*pos[:,1])*w).mean()+.06*false.topk(max(len(z)//10,1)).values.mean()
    if not enable:return cls
    ordering=F.softplus(far-near+margin)*audible[:,1]
    separation=F.softplus(neg-far+.55)*audible[:,0]
    return cls+.55*((ordering+separation)*w).mean()
def save(obj,p):
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(p)
def dump(obj,p):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False))
    tmp.replace(p)
