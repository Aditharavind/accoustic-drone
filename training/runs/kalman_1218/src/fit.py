"""Fit linear fusion on training examples only. Calibrate at four validation alerts per 96 controls."""
from fusion import D,Encoder,series,logits,digest
from any_mix import SPLIT
from night_mix import NEW
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import json,numpy as np,torch
torch.set_num_threads(3)
def synthetic(split):
    data=[];meta=[]
    for path in sorted((D/'cache').glob(split+'_*.npz')):
        with np.load(path) as f:
            meta.extend(json.loads(str(f['meta'])))
            data.append({k:f[k] for k in f.files if k!='meta'})
    assert len(set(a['seed'] for a in meta))=={'train':1440,'val':96,'test':144,'tune':384,'challenge':288}[split]
    return meta,{k:np.concatenate([row[k] for row in data]) for k in data[0]}
def real(sid,sl=slice(None)):
    with np.load(D/'cache'/('real_'+sid+'.npz')) as f:return {k:f[k][sl] for k in f.files}
def batches(data):
    return {k:np.concatenate([z[k] for z in data]) for k in data[0]}
def train(enc):
    meta,v=synthetic('train')
    h,_=enc.encode(v)
    labels=np.tile([0.,1.,1.],len(meta))
    weights=np.array([[1.35,np.clip((x['levels'][0]+22)/20,.1,.9),1.] for x in meta]).ravel()
    data=[]; A=[]; B=[]
    for sid in SPLIT['train']+NEW+['check_2']:
        item=real(sid,slice(27) if sid=='check_2' else slice(None))
        valid=item['valid'].all(1)
        if not valid.any(): continue
        data.append({k:z[valid] for k,z in item.items()})
        pos='__drone__' in sid or sid in NEW
        A.extend([int(pos)]*valid.sum())
        B.extend([1./valid.sum()]*valid.sum())
    xr,_=enc.encode(batches(data))
    print('Fit on',len(h),'synthetic +',len(xr),'three-board real windows')
    x=np.vstack([h,xr]);y=np.r_[labels,A];wt=np.r_[weights,np.array(B)*weights.sum()*.35/sum(B)]
    out={}
    for k,u in [('base',x[:,:134]),('spatial',x)]:
        norm=StandardScaler().fit(u,sample_weight=wt)
        est=LogisticRegression(C=.012,max_iter=1000,tol=1.e-7).fit(norm.transform(u).clip(-5,5),y,sample_weight=wt)
        for name,z in zip(('mean','std','coef','bias'),(norm.mean_,norm.scale_,est.coef_[0],est.intercept_[0])):
            out[k+'_'+name]=z
    np.savez(D/'fusion.npz',**out)
    return out
def maxima(y,r,v,mode):
    shape=v['penalty'].shape
    z=[a.reshape(-1,shape[-1],*a.shape[len(shape):]) if a.ndim>=len(shape) else a.reshape(-1,shape[-1]) for a in (y,r,v['valid'],v['gaps'],v['penalty'])]
    return np.array([max(q['vote'] for q in series(*row,0,mode) if q['vote'] is not None) for row in zip(*z,strict=True)]).reshape(shape[:-1])
def counts(events):
    return [int(events[:,0].sum())]+[int((a & ~events[:,0]).sum()) for a in events[:,1:].T]
def calibrate(enc,model):
    meta,v=synthetic('val')
    h,r=enc.encode(v)
    info={}
    for key in ['base','spatial']:
        for mode in ['fixed','kalman']:
            best=maxima(logits(h,model,key),r,v,mode)
            sorted_bg=np.sort(best[:,0])
            threshold=float(sorted_bg[-5:-3].mean())
            info[key+'_'+mode]=dict(threshold=threshold,validation=counts(best>threshold))
    print(info)
    key=max(['spatial','base'],key=lambda k:sum(info[k+'_kalman']['validation'][1:]))
    cut=info[key+'_kalman']['threshold']
    config=dict(key=key,mode='kalman',threshold=cut,alpha=1.,offset=cut-info['base_kalman']['threshold'],
        sha256=digest(D/'fusion.npz'),comparisons=info)
    (D/'config.json').write_text(json.dumps(config,indent=2))
    print('Selected',key)
if __name__=='__main__':
    enc=Encoder()
    calibrate(enc,train(enc))
