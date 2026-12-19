"""Recalculate decision scales using only held-out ESC-50 fold 4 paired validation scenes."""
import json
import numpy as np
import torch
from physics_mix import ROOT,VAL_BLOCKS
from skyear.physics_ensemble import Committee

if __name__=='__main__':
    torch.set_num_threads(2)
    cfg=json.loads((ROOT/'config.json').read_text())
    x=np.concatenate([np.load(ROOT/'blocks'/f'{i:03d}.npz')['x'] for i in range(VAL_BLOCKS)])
    scores=Committee(cfg).evidence(x[:,:,None,:],np.ones((*x.shape[:2],1),bool))
    cfg['negative_floor']=float(np.quantile(scores[:,0],.50))
    cfg['negative_scale']=max(1.,cfg['negative_floor']-float(np.quantile(scores[:,0],.05)))
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2))
