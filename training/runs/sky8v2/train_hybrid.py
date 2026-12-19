"""Fit a regularized acoustic stack on matched controls. Select using validation only."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from hybrid import support
D=Path('runs/sky8v2/hybrid')
def rows(key):
    with (D/'complete.json').open() as f: n=json.load(f)[key]
    cache=[]
    for i in range(n):
        with np.load(D/f'{key}_{i:04}.npz',allow_pickle=False) as f:
            z=f['z']
            meta=json.loads(str(f['meta']))
            assert z.shape==(3,(11 if meta['start'] else 7),21) and np.isfinite(z).all()
            cache.append((z,meta))
    assert len({m['seed'] for _,m in cache})==n
    return cache
def fit(records,drop=()):
    train=[]
    for z,meta in records:
        use=(z[0,:,0]>=meta['start']+1.5)&np.all(z[:,:,1]>0,axis=0)
        train.append(z[:,use,4:].transpose(1,0,2))
    a=np.concatenate(train)
    mu=a.mean((0,1));sd=np.maximum(a.std((0,1)),.001)
    x=np.clip((a-mu)/sd,-4,4)
    if drop:x[:,:,list(drop)]=0
    target=np.array([0.,1.,1.])
    weight=np.array([2.,.65,1.])
    def loss(p):
        pred=x@p[:-1]+p[-1]
        label=(np.logaddexp(0,pred)-target*pred)*weight
        grad=weight*(expit(pred)-target)
        ranking=pred[:,0:1]-pred[:,1:]+.5
        g=.55*expit(ranking)
        grad[:,0]+=g.sum(1);grad[:,1:]-=g
        v=np.sum(label)+.55*np.logaddexp(0,ranking).sum()
        reg=.025
        return v/len(a)+reg*(p@p), np.r_[np.einsum('nt,ntj->j',grad,x),grad.sum()]/len(a)+2*reg*p
    r=minimize(loss,np.zeros(18),jac=True,method='L-BFGS-B')
    assert r.success
    return dict(version=1,mean=mu.tolist(),scale=sd.tolist(),weights=r.x[:-1].tolist(),bias=float(r.x[-1]),votes=2)
def peak(z,config):
    ok=(z[...,1]>0)&(z[...,2]==0)
    s=support(config,z[...,4:])
    s=np.where(ok,s,-np.inf)
    a,b,c=np.moveaxis(np.lib.stride_tricks.sliding_window_view(np.pad(s,((0,0),(2,0)),constant_values=-np.inf),3,axis=-1),-1,0)
    if config['votes']==3:return np.minimum(np.minimum(a,b),c)
    return np.minimum(c,np.maximum(b,np.where(np.pad(ok,((0,0),(1,0)))[:,:-1],a,-np.inf)))
def caches(records,config):
    base=[];peak_score=[]
    for z,m in records:
        starts=m['start']
        p=peak(z,config)
        after=z[0,:,0]>starts
        base.append([z[0,:,3].any(),*z[1:,after,3].any(1)])
        peak_score.append([p[0].max(),*p[1:,after].max(1)])
    return np.array(base,dtype=bool),np.array(peak_score)
def measure(b):
    return dict(n=len(b),control=int(b[:,0].sum()),weak=int((b[:,1]&~b[:,0]).sum()),equal=int((b[:,2]&~b[:,0]).sum()))
def choose(train,val,drop=()):
    fit_cfg=fit(train,drop)
    best=-1;choice=None
    for v in (2,3):
        cfg=dict(fit_cfg,votes=v)
        b,s=caches(val,cfg)
        # No extra control scene may alert on the reserved calibration set.
        cut=float(np.max(s[~b[:,0],0]))+.02
        assert np.isfinite(cut)
        new=measure(b|(s>cut))
        value=2*new['weak']+new['equal']
        if value>best:
            best=value
            choice=dict(cfg,threshold=cut,calibration=dict(baseline=measure(b),hybrid=new))
    return choice
def compare(data,cfg):
    b,s=caches(data,cfg)
    added=s>cfg['threshold']
    new=b|added
    return dict(baseline=measure(b),hybrid=measure(new),new_controls=int((~b[:,0]&new[:,0]).sum()),
                additional=[int((~b[:,i]&new[:,i]&~new[:,0]).sum()) for i in (1,2)])
if __name__=='__main__':
    tr,va=rows('train'),rows('val')
    cfg=choose(tr,va)
    ablation=choose(tr,va,(5,7,16))
    (D/'hybrid.json').write_text(json.dumps(cfg,indent=2))
    print('chosen',cfg['votes'],cfg['threshold'],cfg['weights'],cfg['calibration'])
    test=rows('test')
    metrics=dict(test=compare(test,cfg),without_whine=compare(test,ablation),
                 at_start=compare([(z,m) for z,m in test if not m['start']],cfg),
                 entering=compare([(z,m) for z,m in test if m['start']],cfg),
                 by_kind={k:compare([(z,m) for z,m in test if m['kind']==k],cfg) for k in sorted({m['kind'] for _,m in test})})
    print(metrics['test'],metrics['without_whine'])
    (D/'results.json').write_text(json.dumps(metrics,indent=2))
