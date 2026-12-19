"""Causal comparisons between disjoint two-second windows. No source metadata as input."""
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d,maximum_filter1d
from scipy.special import expit
ROOT=Path('runs/change_1218')
LAG=6
BANDS=[(10,65),(65,160),(160,400),(400,1024)]
f0=np.geomspace(40,1000,224)
indices=(f0[:,None]*np.arange(1,9)/4).round().astype(int)
idx=np.minimum(indices,1023)
weight=(indices<1024)/np.sqrt(np.arange(1,9))
weight=(weight/np.sqrt((weight**2).sum(1,keepdims=True))).astype('f')
def descriptors(before,now):
    a,b=before.astype('f',copy=False),now.astype('f',copy=False)
    assert a.shape==b.shape and a.shape[1:]==(16,1024)
    vec=[]
    def pool(x):
        for lo,hi in BANDS:
            y=x[:,:,lo:hi]
            top=np.partition(y,-4,axis=2)[:,:,-4:]
            vec.extend([y.mean(2),y.std(2),top.mean(2),top.max(2),np.sqrt(np.square(np.maximum(y,0.)).mean(2))])
    def comb(z):
        peaks=maximum_filter1d(z,3,axis=-1)
        hits=peaks[:,:,idx].clip(0.,14.)
        score=(hits*weight).sum(-1)
        pos=score.argmax(-1)
        best=np.take_along_axis(hits,pos[:,:,None,None],axis=2).squeeze(2)
        vec.extend([score.max(2),score.std(2),score.mean(2),np.sort(best,axis=-1)[:,:,-3],
                    np.partition(score,-6,axis=2)[:,:,-6:].mean(2)])
    tones=[0,1,2,3,4,5,6,8,9,10,11,12,13,14,15]
    pool(b[:,tones])
    comb(b[:,[0,1,9]])
    split=sum(x.shape[1] for x in vec)
    d=b-a
    # Localize increases against the earlier noise, especially when only a few bins move.
    pool(d[:,tones])
    stable=np.maximum(b[:,1],0)*np.maximum(d[:,1],0)
    gain=np.maximum(d[:,13],0)
    product=np.maximum(b[:,0],0)*gain
    onset=(b[:,1]-.7*np.maximum(a[:,1],0)).clip(0,20)
    pool(np.stack([stable,product,onset,b[:,13]*onset,d[:,11]*d[:,13]],axis=1))
    comb(np.stack([onset,d[:,0],d[:,1],d[:,9],product*2],1))
    for lo,hi in BANDS:
        x=a[:,[0,1,9,11,12,13],lo:hi]
        y=b[:,[0,1,9,11,12,13],lo:hi]
        t=x-x.mean(2,keepdims=True);u=y-y.mean(2,keepdims=True)
        vec.extend([(t*u).mean(2)/(x.std(2)*y.std(2)+1e-5),y.std(2)-x.std(2)])
    z=np.concatenate(vec,axis=1)
    if not np.isfinite(z).all():raise ValueError('Non-finite feature')
    return z,split
def vectors(before,now):
    return np.concatenate([descriptors(before[i:i+128],now[i:i+128])[0] for i in range(0,len(now),128)])
def encode(t):
    # Export only numeric tree data. The runtime needs no sklearn or pickle.
    return np.rec.fromarrays([t[k] for k in ['feature_idx','num_threshold','left','right','is_leaf','value']],names='feature,cut,left,right,leaf,value')
def save_forest(clf,p):
    rows=[encode(t[0].nodes) for t in clf._predictors]
    n=len(rows)
    shape=(n,max(map(len,rows)))
    def gather(k,dt):
        x=np.zeros(shape,dtype=dt)
        for j,row in enumerate(rows):x[j,:len(row)]=row[k]
        return x
    np.savez(p,feature=gather('feature','i'),cut=gather('cut','d'),left=gather('left','i'),right=gather('right','i'),
             leaf=gather('leaf',bool),value=gather('value','d'),base=clf._baseline_prediction.item())
class Forest:
    def __init__(self,name='current'):
        with np.load(ROOT/(name+'.npz')) as f:self.tree=dict(f)
    def score(self,x):
        p=self.tree
        trees=np.arange(len(p['feature']))[None,:]
        rows=np.arange(len(x))[:,None]
        nodes=np.zeros((len(x),trees.size),dtype='i')
        for _ in range(32):
            loc=(trees,nodes)
            done=p['leaf'][loc]
            if done.all():return p['base']+p['value'][loc].sum(1)
            branch=x[rows,p['feature'][loc]]<=p['cut'][loc]
            nodes=np.where(done,nodes,np.where(branch,p['left'][loc],p['right'][loc]))
        raise ValueError('Invalid tree depth')
