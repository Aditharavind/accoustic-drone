"""Sequence-level acoustic verification. Input is the three most recent spectra."""
import numpy as np
from difference import Forest,maximum_filter1d,idx,weight
from reject_net import logits,load,DEST,margin
from spectrum_net import scores,restore
from online import read,digest

def embedding(fine,neural):
    a=fine.astype('f',copy=False)
    assert a.shape[1:]==(3,16,1024)
    vec=[neural.reshape(len(a),-1),neural.mean(1),neural.std(1),
         neural.min(1),neural.max(1),neural[:,2]-neural[:,0]]
    # Separate persistent, rising and moving narrowband structure.
    mean=a.mean(1)
    diff=a[:,2]-a[:,0]
    ys=mean[:,[0,1,2,9,11,12,13,14,15]]
    pitch=maximum_filter1d(mean[:,[0,1,9]],3,axis=-1)[:,:,idx].clip(0,14)
    comb=(pitch*weight).sum(-1)
    vec.extend([comb.max(-1),comb.std(-1),comb.mean(-1)])
    for lo,hi in [(10,60),(60,150),(150,320),(320,650),(650,1024)]:
        v=ys[:,:,lo:hi]
        d=diff[:,[0,1,9,11,12,13,14],lo:hi]
        top=np.partition(v,-4,axis=2)[:,:,-4:]
        vec.extend([v.mean(2),v.std(2),v.max(2),top.mean(2),d.std(2),d.max(2)])
        u=a[:,:,[0,1,9,12,13],lo:hi]
        vec.extend([u.min(1).max(2),u.std(1).mean(2),u.max(2).std(1)])
        # Find harmonics on which independent plates agree.
        aligned=np.maximum(v[:,:3],0)*np.maximum(v[:,6:7],0)
        vec.extend([aligned.max(2),aligned.mean(2)])
    return np.concatenate(vec,axis=1)
class Verifier(Forest):
    def __init__(self,train=False,detector=None):
        self.net=detector.reject if detector is not None else load()
        self.nets=detector.eng.nets if detector is not None else [restore(k) for k in ['spectral','harmonic']]
        if not train:
            p=DEST/'verifier.npz'
            if digest(p)!=read(DEST/'verifier.json')['sha256']:raise ValueError('Sequence model checksum mismatch')
            with np.load(p) as f:self.tree=dict(f)
    def encode(self,x,pred=None,z=None):
        if pred is None:pred=np.stack([scores(model,x) for model in self.nets],-1)
        if z is None:z=logits(self.net,x)
        presence=np.logaddexp(z[...,2],z[...,3])-np.logaddexp(z[...,0],z[...,1])
        return np.concatenate([pred,z,presence[...,None],margin(z)[...,None]],-1).astype('f')
    def features(self,x):
        h=self.encode(x)
        return np.concatenate([embedding(x[i:i+96],h[i:i+96]) for i in range(0,len(x),96)])
    def series(self,x,h,valid):
        raw=np.full(valid.shape,np.nan)
        if valid.shape[-1]<3:return raw
        view=np.lib.stride_tricks.sliding_window_view
        windows=view(valid,3,axis=-1).all(-1)
        if not windows.any():return raw
        def assemble(a):
            r=a.reshape(-1,valid.shape[-1],*a.shape[valid.ndim:])
            return np.moveaxis(view(r,3,axis=1),-1,2)
        xh,hh=assemble(x),assemble(h)
        ii,jj=np.where(windows.reshape(-1,windows.shape[-1]))
        def block(i):
            index=(ii[i:i+96],jj[i:i+96])
            return self.score(embedding(xh[index],hh[index]))
        raw[...,2:][windows]=np.concatenate([block(i) for i in range(0,len(ii),96)])
        return raw
